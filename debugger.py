#!/usr/bin/env python3
"""debugger.py — Interactive bytecode debugger.

Step-through debugger for a simple bytecode VM: breakpoints, single-step,
variable inspection, stack traces, watchpoints, and reverse execution
(time-travel debugging via snapshots).

One file. Zero deps. Does one thing well.
"""

import copy
import sys
from dataclasses import dataclass, field
from enum import IntEnum, auto


class Op(IntEnum):
    NOP = 0; LOAD_CONST = 1; LOAD_VAR = 2; STORE_VAR = 3
    ADD = 4; SUB = 5; MUL = 6; DIV = 7
    CMP_LT = 8; CMP_EQ = 9; CMP_GT = 10
    JUMP = 11; JUMP_IF_FALSE = 12; JUMP_IF_TRUE = 13
    CALL = 14; RETURN = 15; PRINT = 16; HALT = 17


@dataclass
class Instruction:
    op: Op
    arg: object = None
    line: int = 0
    source: str = ''

    def __repr__(self):
        if self.arg is not None:
            return f"{self.op.name:16s} {self.arg}"
        return self.op.name


@dataclass
class Frame:
    name: str
    ip: int = 0
    locals: dict = field(default_factory=dict)
    return_addr: int = 0


@dataclass
class Snapshot:
    step: int
    stack: list
    frames: list
    ip: int
    globals: dict


@dataclass
class Watchpoint:
    var: str
    condition: str = ''  # empty = break on any change
    old_value: object = None


class DebugVM:
    """Bytecode VM with debugging support."""

    def __init__(self, code: list[Instruction]):
        self.code = code
        self.stack: list = []
        self.frames: list[Frame] = [Frame('<main>')]
        self.globals: dict = {}
        self.breakpoints: set[int] = set()
        self.watchpoints: list[Watchpoint] = []
        self.snapshots: list[Snapshot] = []
        self.step_count = 0
        self.output: list[str] = []
        self.halted = False
        self.max_snapshots = 1000

    @property
    def ip(self) -> int:
        return self.frames[-1].ip

    @ip.setter
    def ip(self, val):
        self.frames[-1].ip = val

    @property
    def current_frame(self) -> Frame:
        return self.frames[-1]

    def _snapshot(self):
        if len(self.snapshots) >= self.max_snapshots:
            self.snapshots.pop(0)
        self.snapshots.append(Snapshot(
            self.step_count,
            list(self.stack),
            [Frame(f.name, f.ip, dict(f.locals), f.return_addr) for f in self.frames],
            self.ip,
            dict(self.globals),
        ))

    def _restore(self, snap: Snapshot):
        self.stack = list(snap.stack)
        self.frames = [Frame(f.name, f.ip, dict(f.locals), f.return_addr) for f in snap.frames]
        self.globals = dict(snap.globals)
        self.step_count = snap.step

    def step(self) -> tuple[bool, str | None]:
        """Execute one instruction. Returns (halted, breakpoint_reason)."""
        if self.halted or self.ip >= len(self.code):
            self.halted = True
            return True, None

        self._snapshot()
        instr = self.code[self.ip]
        self.ip += 1
        self.step_count += 1

        if instr.op == Op.NOP: pass
        elif instr.op == Op.LOAD_CONST: self.stack.append(instr.arg)
        elif instr.op == Op.LOAD_VAR:
            val = self.current_frame.locals.get(instr.arg, self.globals.get(instr.arg, 0))
            self.stack.append(val)
        elif instr.op == Op.STORE_VAR:
            val = self.stack.pop()
            old = self.current_frame.locals.get(instr.arg, self.globals.get(instr.arg))
            self.current_frame.locals[instr.arg] = val
            # Check watchpoints
            for wp in self.watchpoints:
                if wp.var == instr.arg and old != val:
                    wp.old_value = old
                    return False, f"Watchpoint: {wp.var} changed {old} → {val}"
        elif instr.op == Op.ADD: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a + b)
        elif instr.op == Op.SUB: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a - b)
        elif instr.op == Op.MUL: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a * b)
        elif instr.op == Op.DIV: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a // b if b else 0)
        elif instr.op == Op.CMP_LT: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a < b)
        elif instr.op == Op.CMP_EQ: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a == b)
        elif instr.op == Op.CMP_GT: b, a = self.stack.pop(), self.stack.pop(); self.stack.append(a > b)
        elif instr.op == Op.JUMP: self.ip = instr.arg
        elif instr.op == Op.JUMP_IF_FALSE:
            if not self.stack.pop(): self.ip = instr.arg
        elif instr.op == Op.JUMP_IF_TRUE:
            if self.stack.pop(): self.ip = instr.arg
        elif instr.op == Op.CALL:
            self.frames.append(Frame(str(instr.arg), instr.arg, {}, self.ip))
            self.ip = instr.arg
        elif instr.op == Op.RETURN:
            ret_val = self.stack.pop() if self.stack else None
            frame = self.frames.pop()
            self.ip = frame.return_addr
            if ret_val is not None: self.stack.append(ret_val)
        elif instr.op == Op.PRINT:
            val = self.stack[-1] if self.stack else None
            self.output.append(str(val))
        elif instr.op == Op.HALT:
            self.halted = True
            return True, None

        # Check breakpoints
        if self.ip in self.breakpoints:
            return False, f"Breakpoint at {self.ip}"
        return False, None

    def run(self, max_steps: int = 10000) -> str | None:
        """Run until halt, breakpoint, or max steps."""
        for _ in range(max_steps):
            halted, reason = self.step()
            if halted: return None
            if reason: return reason
        return "Max steps reached"

    def step_back(self, n: int = 1) -> bool:
        """Time-travel: reverse n steps."""
        target = self.step_count - n
        for snap in reversed(self.snapshots):
            if snap.step <= target:
                self._restore(snap)
                return True
        if self.snapshots:
            self._restore(self.snapshots[0])
            return True
        return False

    def add_breakpoint(self, addr: int):
        self.breakpoints.add(addr)

    def remove_breakpoint(self, addr: int):
        self.breakpoints.discard(addr)

    def add_watchpoint(self, var: str):
        self.watchpoints.append(Watchpoint(var))

    def inspect(self) -> dict:
        return {
            'ip': self.ip,
            'step': self.step_count,
            'stack': list(self.stack),
            'locals': dict(self.current_frame.locals),
            'globals': dict(self.globals),
            'current': str(self.code[self.ip]) if self.ip < len(self.code) else 'END',
            'frame': self.current_frame.name,
            'call_stack': [f.name for f in self.frames],
            'halted': self.halted,
        }

    def disassemble(self, start: int = 0, count: int = 10) -> list[str]:
        lines = []
        for i in range(start, min(start + count, len(self.code))):
            marker = '→' if i == self.ip else ' '
            bp = '●' if i in self.breakpoints else ' '
            lines.append(f"{bp}{marker} {i:4d}: {self.code[i]}")
        return lines


def demo():
    print("=== Bytecode Debugger ===\n")

    # Program: compute sum of 1..10
    code = [
        Instruction(Op.LOAD_CONST, 0, source='sum = 0'),        # 0
        Instruction(Op.STORE_VAR, 'sum'),                        # 1
        Instruction(Op.LOAD_CONST, 1, source='i = 1'),           # 2
        Instruction(Op.STORE_VAR, 'i'),                          # 3
        # loop:
        Instruction(Op.LOAD_VAR, 'i', source='while i <= 10:'),  # 4
        Instruction(Op.LOAD_CONST, 10),                          # 5
        Instruction(Op.CMP_GT),                                  # 6
        Instruction(Op.JUMP_IF_TRUE, 15),                        # 7
        Instruction(Op.LOAD_VAR, 'sum', source='sum += i'),      # 8
        Instruction(Op.LOAD_VAR, 'i'),                           # 9
        Instruction(Op.ADD),                                     # 10
        Instruction(Op.STORE_VAR, 'sum'),                        # 11
        Instruction(Op.LOAD_VAR, 'i', source='i += 1'),          # 12
        Instruction(Op.LOAD_CONST, 1),                           # 13
        Instruction(Op.ADD),                                     # 14: oops, should store
    ]
    # Fix: need store_var i and jump back
    code = [
        Instruction(Op.LOAD_CONST, 0),     # 0: push 0
        Instruction(Op.STORE_VAR, 'sum'),   # 1: sum = 0
        Instruction(Op.LOAD_CONST, 1),      # 2: push 1
        Instruction(Op.STORE_VAR, 'i'),     # 3: i = 1
        Instruction(Op.LOAD_VAR, 'i'),      # 4: push i
        Instruction(Op.LOAD_CONST, 11),     # 5: push 11
        Instruction(Op.CMP_LT),             # 6: i < 11?
        Instruction(Op.JUMP_IF_FALSE, 16),  # 7: if not, exit
        Instruction(Op.LOAD_VAR, 'sum'),    # 8
        Instruction(Op.LOAD_VAR, 'i'),      # 9
        Instruction(Op.ADD),                # 10
        Instruction(Op.STORE_VAR, 'sum'),   # 11: sum += i
        Instruction(Op.LOAD_VAR, 'i'),      # 12
        Instruction(Op.LOAD_CONST, 1),      # 13
        Instruction(Op.ADD),                # 14
        Instruction(Op.STORE_VAR, 'i'),     # 15: i += 1
        Instruction(Op.JUMP, 4),            # 16: loop back -- wait, should be before halt
    ]
    # Fix indices
    code[7] = Instruction(Op.JUMP_IF_FALSE, 17)
    code.append(Instruction(Op.HALT))  # 17

    # but jump at 16 goes to 4, and halt is at 17
    # when i=11, jump_if_false goes to 17 which is halt. Fix:
    code = code[:16]
    code.append(Instruction(Op.JUMP, 4))   # 16: back to loop
    code.append(Instruction(Op.LOAD_VAR, 'sum'))  # 17: push result
    code.append(Instruction(Op.PRINT))     # 18
    code.append(Instruction(Op.HALT))      # 19
    code[7] = Instruction(Op.JUMP_IF_FALSE, 17)

    dbg = DebugVM(code)

    # Set breakpoint at the PRINT
    dbg.add_breakpoint(18)
    dbg.add_watchpoint('sum')

    print("Disassembly:")
    for line in dbg.disassemble(0, 20):
        print(f"  {line}")

    # Run
    reason = dbg.run()
    print(f"\nStopped: {reason}")
    print(f"State: {dbg.inspect()}")

    # Continue
    dbg.remove_breakpoint(18)
    for wp in dbg.watchpoints: dbg.watchpoints.clear()
    reason = dbg.run()
    print(f"\nFinal: sum = {dbg.current_frame.locals.get('sum')}")
    print(f"Output: {dbg.output}")

    # Time travel
    dbg.step_back(5)
    print(f"\nAfter step_back(5): step={dbg.step_count}, i={dbg.current_frame.locals.get('i')}")


if __name__ == '__main__':
    if '--test' in sys.argv:
        # Simple program
        code = [
            Instruction(Op.LOAD_CONST, 10),
            Instruction(Op.STORE_VAR, 'x'),
            Instruction(Op.LOAD_CONST, 20),
            Instruction(Op.STORE_VAR, 'y'),
            Instruction(Op.LOAD_VAR, 'x'),
            Instruction(Op.LOAD_VAR, 'y'),
            Instruction(Op.ADD),
            Instruction(Op.STORE_VAR, 'z'),
            Instruction(Op.HALT),
        ]
        dbg = DebugVM(code)
        # Step through
        for _ in range(9):
            dbg.step()
        assert dbg.current_frame.locals['z'] == 30
        assert dbg.halted
        # Breakpoint
        dbg2 = DebugVM(code)
        dbg2.add_breakpoint(4)
        reason = dbg2.run()
        assert 'Breakpoint' in reason
        assert dbg2.ip == 4
        # Watchpoint
        dbg3 = DebugVM(code)
        dbg3.add_watchpoint('x')
        reason = dbg3.run()
        assert 'Watchpoint' in reason and 'x' in reason
        # Time travel
        dbg4 = DebugVM(code)
        dbg4.run()
        step_before = dbg4.step_count
        dbg4.step_back(3)
        assert dbg4.step_count < step_before
        # Disassemble
        lines = dbg4.disassemble(0, 5)
        assert len(lines) == 5
        # Inspect
        info = dbg4.inspect()
        assert 'ip' in info and 'stack' in info
        print("All tests passed ✓")
    else:
        demo()
