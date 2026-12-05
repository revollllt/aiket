"""Binary layout of standalone per-warp trace buffers."""
WARP_HEADER_BYTES = 32
WARP_RECORD_BYTES = 8
WARP_SYNC_RECORD_BYTES = 16
SITE_ID_BITS = 6
SITE_ID_MASK = (1 << SITE_ID_BITS) - 1
MAX_STANDALONE_SITES = SITE_ID_MASK  # 1..63; 0 is reserved for empty slots
