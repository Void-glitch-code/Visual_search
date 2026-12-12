
import math

from fastapi import HTTPException, status
from redis.exceptions import RedisError

from database.redis_client import get_redis


FIXED_WINDOW_SCRIPT = """
local current = redis.call("INCR", KEYS[1])

if current == 1 then
    redis.call("PEXPIRE", KEYS[1], ARGV[1])
end

local ttl = redis.call("PTTL", KEYS[1])

return {current, ttl}
"""


async def enforce_rate_limit(
    endpoint: str,
    client_ip: str,
    limit: int,
    window_seconds: int = 60,
) -> None:

    key = f"visual_search:rate_limit:{endpoint}:{client_ip}"

    try:
        redis_client = get_redis()

        result = await redis_client.eval(
            FIXED_WINDOW_SCRIPT,
            1,
            key,
            window_seconds * 1000,
        )

        request_count = int(result[0])
        ttl_ms = int(result[1])

    except (RedisError, RuntimeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Rate limiting service is temporarily unavailable.",
        ) from exc

    if request_count > limit:
        retry_after = max(1, math.ceil(ttl_ms / 1000))

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )
