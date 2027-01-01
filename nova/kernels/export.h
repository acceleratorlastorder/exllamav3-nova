#pragma once

#ifdef _WIN32
#define NOVA_EXPORT extern "C" __declspec(dllexport)
#else
#define NOVA_EXPORT extern "C" __attribute__((visibility("default")))
#endif
