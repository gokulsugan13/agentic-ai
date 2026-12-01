"""Production multi-tenant Desk service, gateway, job queue, and release manager (Challenge 15)."""

from .app import DeskProductionService
from .gateway import AIGateway, GatewayResponse, ProviderOutageError
from .jobs import DurableJobQueue
from .release import ReleaseManager
from .tenant import (
    DEFAULT_TENANT_TOKENS,
    IdentityContext,
    TenantIsolatedMemoryStore,
    TenantIsolatedVectorStore,
)

__all__ = [
    "AIGateway",
    "DEFAULT_TENANT_TOKENS",
    "DeskProductionService",
    "DurableJobQueue",
    "GatewayResponse",
    "IdentityContext",
    "ProviderOutageError",
    "ReleaseManager",
    "TenantIsolatedMemoryStore",
    "TenantIsolatedVectorStore",
]
