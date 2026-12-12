CC ?= gcc
MODE ?= asan
ifeq ($(MODE),asan)
SAN := -fsanitize=address,undefined -fno-omit-frame-pointer
OPT := -g
else
SAN :=
OPT := -O3 -DNDEBUG
endif
BASE ?= -D_POSIX_C_SOURCE=200809L -std=c11 -Wall -Wextra -Iinclude -g -MMD $(OPT)
CFLAGS := $(BASE) $(SAN)
LDFLAGS := $(SAN)
LDLIBS := -pthread -lm
SRCS := $(wildcard src/*.c)
OBJS := $(SRCS:src/%.c=build/$(MODE)/%.o)
TESTS := $(patsubst tests/test_%.c,build/$(MODE)/test_%,$(wildcard tests/test_*.c))
all: $(TESTS)
build/$(MODE):
	mkdir -p build/$(MODE)
build/$(MODE)/%.o: src/%.c | build/$(MODE)
	$(CC) $(CFLAGS) -c $< -o $@
build/$(MODE)/test_%: tests/test_%.c $(OBJS) | build/$(MODE)
	$(CC) $(CFLAGS) $< $(OBJS) $(LDFLAGS) $(LDLIBS) -o $@
run: all
	@for t in $(TESTS); do echo "== $$t"; ./$$t; echo "exit=$$?"; done
bench:
	@$(MAKE) MODE=release build/release/test_matmul_2x2
	@./build/release/test_matmul_2x2
clean:
	rm -rf build
-include $(wildcard build/*/*.d)
.PHONY: all run clean
