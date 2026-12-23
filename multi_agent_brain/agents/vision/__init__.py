"""Vision / Document Agent package."""
from .vision_agent import VisionAgent
from .document import Document, ExtractionError, Page, Block, BlockKind
from .extractors import ExtractionLimits, SUPPORTED_EXTENSIONS, extract_document
from .chunker import Chunk, ChunkConfig, chunk_document
from .retriever import HybridRetriever, RetrievalConfig
from .grounding import GroundingVerifier, AnswerPayload
from .vision_backend import OllamaClient, VisionBackendError, VisionReader

__all__ = [
    "VisionAgent",
    "Document", "Page", "Block", "BlockKind", "ExtractionError",
    "ExtractionLimits", "SUPPORTED_EXTENSIONS", "extract_document",
    "Chunk", "ChunkConfig", "chunk_document",
    "HybridRetriever", "RetrievalConfig",
    "GroundingVerifier", "AnswerPayload",
    "OllamaClient", "VisionBackendError", "VisionReader",
]
