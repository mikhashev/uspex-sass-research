LLM_ASM_DIR ?= ../../llm.asm
SSE2 ?= 1
SM120 ?= 0
NASM ?= nasm
LD ?= ld

DENSE_DIR := $(LLM_ASM_DIR)/00-engine/kernels/sm86/dense
# The SASS the harness uploads. A candidate search points this at its own file,
# which defines sass_kernels_start, sass_kernels_end and the two kernels; the
# default is the whole upstream set, which takes nasm about 1.4 s to assemble.
KERNELS_ASM ?= $(DENSE_DIR)/kernels_sm86.asm
SHARED_DIR := $(LLM_ASM_DIR)/shared
HTTP_DIR := $(LLM_ASM_DIR)/00-engine/runtime/http-server
BUILD_DIR := build

NASM_FLAGS := -Werror -f elf64 -DSSE2=$(SSE2) -I./ -I$(DENSE_DIR)/ -I$(HTTP_DIR)/ -I$(SHARED_DIR)/
ifeq ($(SM120),1)
NASM_FLAGS += -DSASS_SM120
endif

OBJS := \
	$(BUILD_DIR)/q81_bench.o \
	$(BUILD_DIR)/kernels_sm86.o \
	$(BUILD_DIR)/nvrm.o \
	$(BUILD_DIR)/syscalls.o \
	$(BUILD_DIR)/math.o

TARGET := $(BUILD_DIR)/q81_bench

.PHONY: all clean verify-sse2 test

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/q81_bench.o: q81_bench.asm | $(BUILD_DIR)
	$(NASM) $(NASM_FLAGS) -o $@ $<

$(BUILD_DIR)/kernels_sm86.o: $(KERNELS_ASM) | $(BUILD_DIR)
	$(NASM) $(NASM_FLAGS) -o $@ $<

$(BUILD_DIR)/nvrm.o: $(DENSE_DIR)/nvrm.asm | $(BUILD_DIR)
	$(NASM) $(NASM_FLAGS) -o $@ $<

$(BUILD_DIR)/syscalls.o: $(SHARED_DIR)/syscalls.asm | $(BUILD_DIR)
	$(NASM) $(NASM_FLAGS) -o $@ $<

$(BUILD_DIR)/math.o: $(SHARED_DIR)/math.asm | $(BUILD_DIR)
	$(NASM) $(NASM_FLAGS) -o $@ $<

$(TARGET): $(OBJS)
	$(LD) -static -nostdlib -z noexecstack -o $@ $^

verify-sse2: $(OBJS)
ifeq ($(SSE2),1)
	python3 $(LLM_ASM_DIR)/scripts/check_isa.py --profile sse2 $(BUILD_DIR)/q81_bench.o $(BUILD_DIR)/nvrm.o $(BUILD_DIR)/syscalls.o $(BUILD_DIR)/math.o
endif

test: $(TARGET) verify-sse2
	./$(TARGET) --test-only

clean:
	rm -rf $(BUILD_DIR)
