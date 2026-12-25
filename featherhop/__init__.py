"""FeatherHop: a multi-query adapter for multi-hop retrieval over a frozen BGE-M3 index."""
from featherhop.encoder import FrozenEncoder
from featherhop.model import FeatherHop
from featherhop.search import MultiHopRetriever

__all__ = ["FrozenEncoder", "FeatherHop", "MultiHopRetriever"]
