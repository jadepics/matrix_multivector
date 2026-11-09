#ifndef MV_PARTITION_H
#define MV_PARTITION_H
#include <stddef.h>

/* Dividiamo total elementi in parts blocchi, dando il resto ai primi blocchi. */
size_t partition_size(size_t total, int parts, int coordinate);
size_t partition_offset(size_t total, int parts, int coordinate);
#endif
