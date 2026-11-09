#include "partition.h"

size_t partition_size(size_t total, int parts, int coordinate)
{
    size_t base = total / (size_t)parts;
    size_t remainder = total % (size_t)parts;
    return base + ((size_t)coordinate < remainder ? 1u : 0u);
}

size_t partition_offset(size_t total, int parts, int coordinate)
{
    size_t base = total / (size_t)parts;
    size_t remainder = total % (size_t)parts;
    size_t before = (size_t)coordinate;
    /* coordinate * base + min(coordinate, remainder). */
    return before * base + (before < remainder ? before : remainder);
}
