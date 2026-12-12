CC ?= gcc
BASE ?= -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -g -MMD
MODE ?= asan
ifeq ($(MODE),asan)
SAN := -fsanitize=address,undefined -fno-omit-frame-pointer
else
SAN :=
endif
ifeq ($(MODE),opt)
OPT ?= -O3 -march=native
else
OPT :=
endif
CFLAGS := $(BASE) $(SAN) $(OPT) -pthread
LDFLAGS := $(SAN)
SRCS := $(wildcard src/*.c)
OBJS := $(SRCS:src/%.c=build/$(MODE)/%.o)
TESTS := $(patsubst tests/test_%.c,build/$(MODE)/test_%,$(wildcard tests/test_*.c))
all: $(TESTS)
build/$(MODE):
	mkdir -p build/$(MODE)
build/$(MODE)/%.o: src/%.c | build/$(MODE)
	$(CC) $(CFLAGS) -c $< -o $@
build/$(MODE)/test_%: tests/test_%.c $(OBJS) | build/$(MODE)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) -lm -o $@
run: all
	@for t in $(TESTS); do echo "== $$t"; ./$$t; echo "exit=$$?"; done
clean:
	rm -rf build
-include $(wildcard build/*/*.d)
.SECONDARY: $(OBJS)
.PHONY: all run clean
