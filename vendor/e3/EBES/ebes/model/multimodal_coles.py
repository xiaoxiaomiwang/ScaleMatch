import torch
from torch import nn

from .agg import TakeLastHidden
from .basemodel import BaseModel
from .preprocess import Batch2Seq
from .seq2seq import GRU
from ..data.multimodal_loading import MultiModalBatch
from ..types import Seq


class DialogEmbeddingEncoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        projection_size: int,
        hidden_size: int,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.projection = nn.Linear(input_size, projection_size)
        self.encoder = GRU(
            input_size=projection_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.aggregation = TakeLastHidden()
        self._out_dim = hidden_size

    @property
    def output_dim(self):
        return self._out_dim

    def forward(
        self,
        embeddings: torch.Tensor,
        lengths: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        seq = Seq(tokens=self.projection(embeddings), lengths=lengths, time=time)
        return self.aggregation(self.encoder(seq))


class ModalSequenceEncoder(nn.Module):
    def __init__(
        self,
        *,
        cat_cardinalities: dict[str, int],
        num_features: list[str] | None,
        cat_emb_dim: int,
        num_emb_dim: int,
        time_process: str,
        num_norm: bool,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        self.preprocess = Batch2Seq(
            cat_cardinalities=cat_cardinalities,
            num_features=num_features,
            cat_emb_dim=cat_emb_dim,
            num_emb_dim=num_emb_dim,
            time_process=time_process,
            num_norm=num_norm,
        )
        self.encoder = GRU(
            input_size=self.preprocess.output_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.aggregation = TakeLastHidden()
        self._out_dim = hidden_size

    @property
    def output_dim(self):
        return self._out_dim

    def forward(self, batch) -> torch.Tensor:
        return self.aggregation(self.encoder(self.preprocess(batch)))


class MultiModalCoLESEncoder(BaseModel):
    def __init__(
        self,
        *,
        trx_cat_cardinalities: dict[str, int],
        trx_num_features: list[str],
        geo_cat_cardinalities: dict[str, int],
        cat_emb_dim: int,
        num_emb_dim: int,
        time_process: str,
        num_norm: bool,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        dialog_embedding_dim: int,
        dialog_projection_size: int,
        dialog_hidden_size: int | None = None,
    ):
        super().__init__()
        dialog_hidden_size = dialog_hidden_size or hidden_size
        dialog_input_size = dialog_embedding_dim + (1 if time_process != "none" else 0)

        self.trx_encoder = ModalSequenceEncoder(
            cat_cardinalities=trx_cat_cardinalities,
            num_features=trx_num_features,
            cat_emb_dim=cat_emb_dim,
            num_emb_dim=num_emb_dim,
            time_process=time_process,
            num_norm=num_norm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.geo_encoder = ModalSequenceEncoder(
            cat_cardinalities=geo_cat_cardinalities,
            num_features=[],
            cat_emb_dim=cat_emb_dim,
            num_emb_dim=num_emb_dim,
            time_process=time_process,
            num_norm=num_norm,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.dialog_encoder = DialogEmbeddingEncoder(
            input_size=dialog_input_size,
            projection_size=dialog_projection_size,
            hidden_size=dialog_hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self._out_dim = (
            self.trx_encoder.output_dim
            + self.geo_encoder.output_dim
            + self.dialog_encoder.output_dim
        )

    @property
    def output_dim(self):
        return self._out_dim

    def forward(self, batch: MultiModalBatch) -> torch.Tensor:
        trx_vec = self.trx_encoder(batch.trx)
        geo_vec = self.geo_encoder(batch.geo) * batch.geo_present[:, None]
        dialog_vec = self.dialog_encoder(
            batch.dialog_embeddings,
            batch.dialog_lengths,
            batch.dialog_time,
        ) * batch.dialog_present[:, None]
        return torch.cat([trx_vec, geo_vec, dialog_vec], dim=1)
