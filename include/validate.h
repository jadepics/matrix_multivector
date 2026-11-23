#ifndef MV_VALIDATE_H
#define MV_VALIDATE_H
#include "mvm.h"
#include "options.h"

typedef struct {
    int performed, passed;
    double relative_error, max_abs_error, max_normalized_error;
} Validation;
Validation validate_result(const Grid *g, const Workspace *w, const Options *o);
double result_checksum(const Grid *g, const Workspace *w);
#endif
