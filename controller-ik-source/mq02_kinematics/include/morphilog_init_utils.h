#ifndef MORPHILOG_INIT_UTILS_H
#define MORPHILOG_INIT_UTILS_H

#include <cstdio>

#include "log_manager.h"

inline bool initMorphilogForNode()
{
  return MORPHILOG_INIT_NODE();
}

#endif  // MORPHILOG_INIT_UTILS_H
