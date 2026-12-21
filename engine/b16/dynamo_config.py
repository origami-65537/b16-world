"""Dynamo runtime configuration owned by compile setup sites."""

import torch


# Ring positions plus fill/steady variants exceed Dynamo's default eight
# compile-cache entries. This belongs with compilation setup, not with cache
# preparation, because it configures the compiler rather than cache state.
def configure_dynamo_cache_limit(min_entries=128):
    torch._dynamo.config.cache_size_limit = max(
        torch._dynamo.config.cache_size_limit, min_entries)
