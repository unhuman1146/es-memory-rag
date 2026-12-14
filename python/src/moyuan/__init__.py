"""墨渊: evidence-based memory with explicit learned and reference retrieval."""
from .contracts import HumanMessage, Context
from .service import MemoryService
from .ai_hub import AIHub, AIHubError, Completion, MemoryAgent, ModelEndpoint
from .mcp_server import MCPServer
from .graph_raptor import GraphDocument, GraphRAGBackend, RaptorBackend, RaptorNode
from .adapters.colbert import (ColBERTBackend, ColBERTError, ColBERTSearcherBackend,
                                ColBERTServiceBackend, HashingTokenEncoder,
                                TransformersColBERTEncoder, maxsim)
from .adaptive_retrieval import (AdaptiveRetrievalController, Evidence, FunctionBackend,
                                  QueryRouter, RetrievalBudget, RetrievalPlan)
from .adaptive_memory import AdaptiveMemoryAdapter
from .learned_memory import LearnedMemoryFactory
from .learned_retrieval import LearnedMemoryIndex, UtilityRouter
from .adapters.qwen3 import Qwen3Embedding, Qwen3Reranker

from .version import __version__
__all__ = ['MemoryService', 'HumanMessage', 'Context', 'AIHub', 'AIHubError',
           'Completion', 'MemoryAgent', 'ModelEndpoint', 'MCPServer',
           'AdaptiveRetrievalController', 'AdaptiveMemoryAdapter', 'LearnedMemoryFactory',
           'LearnedMemoryIndex', 'UtilityRouter', 'Qwen3Embedding', 'Qwen3Reranker', 'Evidence', 'FunctionBackend',
           'QueryRouter', 'RetrievalBudget', 'RetrievalPlan', 'ColBERTBackend',
           'ColBERTError', 'ColBERTSearcherBackend', 'ColBERTServiceBackend',
           'HashingTokenEncoder', 'TransformersColBERTEncoder', 'maxsim',
           'GraphDocument', 'GraphRAGBackend', 'RaptorBackend', 'RaptorNode']
