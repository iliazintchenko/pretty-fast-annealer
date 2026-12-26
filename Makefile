# Builds the native UHPS engine (uhps/_anneal/bindings.py loads it).
# The SIMD path (SVE, NEON, AVX-512, AVX2 or scalar) follows from ARCH_FLAGS; the default targets this machine.
# -ffp-contract=off is required: the kernel rescores the winning chunk of spins and looks for the exact maximum
# the main loop found, so the compiler may not fuse multiply-adds in one place and not the other.

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
ARCH_FLAGS ?= -march=native
else
ARCH_FLAGS ?= -mcpu=native
endif

SRC := uhps/native/uhps.c
LIB := uhps/native/libuhps.so

# uhps.c includes the library's files (its header lists them) and route_sp.h; spin.c, categorical.c and swap.c include
# the <name>_<path>.c that matches the target, and mipt.c includes basis.h
$(LIB): $(SRC) $(wildcard uhps/native/*.c uhps/native/*.h)
	$(CC) -O3 -ffp-contract=off -fPIC -shared $(ARCH_FLAGS) -o $@ $(SRC) -lm

.PHONY: clean
clean:
	rm -f $(LIB)
