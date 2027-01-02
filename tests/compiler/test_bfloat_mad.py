# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Adreno 830 mad32.bf16 lowering for widened bfloat16 multiply-add, including packed bfloat2 matrices and safety guards."""
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

import air
import lab
import test_matrices
from test_matrices import PLACE, SMALL, declare, declare_product, load, product, store


def disasm(source, stage='COMPUTE', extra_debug=''):
    """Disassembly and NIR of SOURCE with ISA encode/decode round-trip enabled."""
    flag = {'COMPUTE': 'cs', 'FRAGMENT': 'fs'}[stage]
    debug = f'{flag},asmroundtrip' + (f',{extra_debug}' if extra_debug else '')
    return subprocess.run(
        [sys.executable, '-c', f'import air, lab, sys; lab.compile(air.assemble(sys.stdin.read()), lab.{stage})'],
        input=source,
        text=True,
        env={**os.environ, 'IR3_SHADER_DEBUG': debug},
        cwd=Path(__file__).parent,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=True,
    ).stdout


def native_asm(text):
    return text.split('Native code')[-1]


def preamble_asm(code):
    match = re.search(r'\bshps\b(.*?)\bshpe\b', code, re.S)
    return match.group(1) if match else ''


def mad32_bf16_lines(code):
    return [line.strip() for line in code.splitlines() if re.search(r'\bmad32\.bf16\b', line)]


def metrics(code):
    stats = ' | '.join(re.findall(r'\d+ (?:instructions|full|half|max_waves)[^\n,]*', code))
    return (
        f'mad32.bf16={len(mad32_bf16_lines(code))} '
        f'mad.f32={len(re.findall(r"\bmad\.f32\b", code))} '
        f'shl.b={len(re.findall(r"\bshl\.b\b", code))} '
        f'and.b={len(re.findall(r"\band\.b\b", code))} '
        f'[{stats}]'
    )


class BFloatMad(unittest.TestCase):
    def assertValidMad32Bf16(self, code):
        """Every mad32.bf16 avoids rptN, half-constant (hc) src0/src1, and shared-register src1."""
        for line in mad32_bf16_lines(code):
            self.assertNotRegex(line, r'\(rpt\d+\)', line)
            operands = line.split('mad32.bf16', 1)[1].split(',')
            self.assertGreaterEqual(len(operands), 4, line)
            for src in operands[1:3]:
                self.assertNotRegex(src, r'\bh?c(?:\d+\.|<)', line)
            self.assertNotRegex(operands[2], r'\bh?sr\d+\.', line)

    def run_kernel(self, body, inputs, outputs, data, declarations='', extra=()):
        text = air.kernel(body, inputs, outputs, declarations, extra=extra)
        nir, header = lab.compile(air.assemble(text), lab.COMPUTE)
        count = len(data[0])
        buffers = [lab.Buffer(air.pack(t, values)) for t, values in zip(inputs, data)]
        out = [lab.Buffer(bytes(air.stride(t) * count)) for t in outputs]
        all_bufs = buffers + out
        lab.dispatch(
            nir,
            header,
            lab.record(header, lab.Heap(), {n: m.address for n, m in enumerate(all_bufs)}),
            (1, 1, 1),
            (count, 1, 1),
            simdgroup=32 if extra else 4,
        )
        return text, [air.unpack(t, m.bytes()) for t, m in zip(outputs, out)]

    def test_scalar_bfloat_muladd_fast_and_strict(self):
        """Scalar bfloat * bfloat + float lowers to mad32.bf16 under both fast and strict FP math control."""
        a = [1.5, -2.25, 0.0, -0.0, 0.125, 3.5, -4.0, 2.0 ** -14]
        b = [2.0, 1.5, 3.0, 4.0, -8.0, 0.5, -0.25, 4.0]
        c = [0.25, 1.0, -0.0, 0.0, 1.5, -2.0, 3.0, 0.5]
        for flag in ('fast ', ''):
            with self.subTest(flag=flag.strip() or 'strict'):
                body = f'''%fa = fpext bfloat %x0 to float
%fb = fpext bfloat %x1 to float
%p = fmul {flag}float %fa, %fb
%r0 = fadd {flag}float %p, %x2'''
                text, (got,) = self.run_kernel(body, ['bfloat', 'bfloat', 'float'], ['float'], [a, b, c])
                code = native_asm(disasm(text))
                self.assertEqual(1, len(mad32_bf16_lines(code)), metrics(code))
                self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))
                self.assertValidMad32Bf16(code)
                self.assertEqual([x * y + z for x, y, z in zip(a, b, c)], got)

    def test_multi_component_vector_bfloat_dot(self):
        """Multi-component <4 x bfloat> loads preserve every lane swizzle and emit four mad32.bf16."""
        a = [(1.0, -2.0, 0.5, 4.0), (0.25, 3.0, -1.5, 2.0)]
        b = [(2.0, 0.5, -4.0, 1.5), (4.0, -1.0, 2.0, 0.5)]
        c = [0.75, -3.5]
        body = '''%fa = fpext <4 x bfloat> %x0 to <4 x float>
%fb = fpext <4 x bfloat> %x1 to <4 x float>
%a0 = extractelement <4 x float> %fa, i32 0
%a1 = extractelement <4 x float> %fa, i32 1
%a2 = extractelement <4 x float> %fa, i32 2
%a3 = extractelement <4 x float> %fa, i32 3
%y0 = extractelement <4 x float> %fb, i32 0
%y1 = extractelement <4 x float> %fb, i32 1
%y2 = extractelement <4 x float> %fb, i32 2
%y3 = extractelement <4 x float> %fb, i32 3
%m0 = fmul fast float %a0, %y0
%s0 = fadd fast float %m0, %x2
%m1 = fmul fast float %a1, %y1
%s1 = fadd fast float %m1, %s0
%m2 = fmul fast float %a2, %y2
%s2 = fadd fast float %m2, %s1
%m3 = fmul fast float %a3, %y3
%r0 = fadd fast float %m3, %s2'''
        text, (got,) = self.run_kernel(body, ['<4 x bfloat>', '<4 x bfloat>', 'float'], ['float'], [a, b, c])
        code = native_asm(disasm(text))
        self.assertEqual(4, len(mad32_bf16_lines(code)), metrics(code))
        self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))
        self.assertValidMad32Bf16(code)
        self.assertEqual([z + sum(x * y for x, y in zip(u, v)) for u, v, z in zip(a, b, c)], got)

    def test_bfloat_square_same_operand(self):
        """RMSNorm-style bf * bf + acc reuses the same half register cleanly."""
        a = [1.5, -2.5, 0.5, 3.0]
        c = [0.25, 1.0, 2.0, -0.5]
        body = '''%fa = fpext bfloat %x0 to float
%p = fmul fast float %fa, %fa
%r0 = fadd fast float %p, %x1'''
        text, (got,) = self.run_kernel(body, ['bfloat', 'float'], ['float'], [a, c])
        code = native_asm(disasm(text))
        self.assertEqual(1, len(mad32_bf16_lines(code)), metrics(code))
        self.assertValidMad32Bf16(code)
        self.assertEqual([x * x + z for x, z in zip(a, c)], got)

    def test_simdgroup_matrix_8x8_bfloat(self):
        """Native and MLX-widened 8x8 bfloat simdgroup_matrix multiply-accumulate emit 16 mad32.bf16."""
        F, B = 'float', 'bfloat'
        for types in ((F, B, B, F), (B, B, B, B)):
            with self.subTest(types=types):
                body = ''.join(f'%m{n} = call <64 x {t}> {load(t)}(ptr addrspace(1) %b{n}, {SMALL})\n' for n, t in enumerate(types[1:]))
                body += (
                    f'%m = call fast <64 x {types[0]}> {product(*types)}('
                    f'{", ".join(f"<64 x {t}> %m{n}" for n, t in enumerate(types[1:]))})\n'
                    f'call void {store(types[0])}(<64 x {types[0]}> %m, ptr addrspace(1) %b3, {SMALL})'
                )
                lanes = [{'bfloat': 'i16'}.get(t, t) for t in (*types[1:], types[0])]
                text = air.kernel(
                    body,
                    lanes,
                    [],
                    declare(*set(types)) + declare_product(*types),
                    extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')],
                )
                code = native_asm(disasm(text))
                self.assertEqual(16, len(mad32_bf16_lines(code)), metrics(code))
                self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))
                self.assertValidMad32Bf16(code)

        # MLX-style widened bfloat -> float8x8 matmul
        own = PLACE + '%eight = shl i32 %row, 3\n%own = add i32 %eight, %column\n'
        body = (
            own
            + test_matrices.Matrices.widened('bfloat', 0, 'm0')
            + test_matrices.Matrices.widened('bfloat', 1, 'm1')
            + f'''%m2 = call <64 x float> {load('float')}(ptr addrspace(1) %b2, {SMALL})
%m = call fast <64 x float> {product(F, F, F, F)}(<64 x float> %m0, <64 x float> %m1, <64 x float> %m2)
call void {store('float')}(<64 x float> %m, ptr addrspace(1) %b3, {SMALL})'''
        )
        text = air.kernel(
            body,
            ['i16', 'i16', 'float', 'float'],
            [],
            declare('float') + declare_product(F, F, F, F),
            extra=[('i32 %lane', '!"air.thread_index_in_simdgroup"')],
        )
        code = native_asm(disasm(text))
        self.assertEqual(16, len(mad32_bf16_lines(code)), metrics(code))
        self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))
        self.assertValidMad32Bf16(code)

    def test_uniform_bfloat_non_preamble_and_const_acc(self):
        """Uniform bfloat multiplicands with per-thread or constant accumulator stay off scalar ALU and round-trip."""
        body = '''%u0 = load bfloat, ptr addrspace(1) %b0
%fa = fpext bfloat %u0 to float
%fb = fpext bfloat %x1 to float
%p = fmul fast float %fa, %fb
%r0 = fadd fast float %p, 1.5'''
        text = air.kernel(body, ['bfloat', 'bfloat'], ['float'])
        code = native_asm(disasm(text))
        self.assertEqual(1, len(mad32_bf16_lines(code)), metrics(code))
        self.assertValidMad32Bf16(code)

        # Purely uniform bfloat muladd compiled outside preamble (nopreamble) directly exercises
        # the non-divergent use_shared=false guard for nir_op_bffmad_mixed_ir3.
        body2 = '''%u0 = load bfloat, ptr addrspace(1) %b0
%u1 = load bfloat, ptr addrspace(1) %b1
%u2 = load float, ptr addrspace(1) %b2
%fa = fpext bfloat %u0 to float
%fb = fpext bfloat %u1 to float
%p = fmul fast float %fa, %fb
%r0 = fadd fast float %p, %u2'''
        text2 = air.kernel(body2, ['bfloat', 'bfloat', 'float'], ['float'])
        code2 = native_asm(disasm(text2, extra_debug='nopreamble'))
        self.assertEqual(1, len(mad32_bf16_lines(code2)), metrics(code2))
        self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code2)), metrics(code2))
        self.assertValidMad32Bf16(code2)

    def test_preamble_uniform_bfloat_keeps_scalar_alu(self):
        """Purely uniform bfloat multiply-add hoisted into early preamble does not emit mad32.bf16 inside preamble."""
        body = '''%u0 = load bfloat, ptr addrspace(1) %b0
%u1 = load bfloat, ptr addrspace(1) %b1
%u2 = load float, ptr addrspace(1) %b2
%fa = fpext bfloat %u0 to float
%fb = fpext bfloat %u1 to float
%p = fmul fast float %fa, %fb
%r0 = fadd fast float %p, %u2'''
        text = air.kernel(body, ['bfloat', 'bfloat', 'float'], ['float'])
        code = native_asm(disasm(text))
        preamble = preamble_asm(code)
        self.assertTrue(preamble, metrics(code))
        self.assertEqual(0, len(mad32_bf16_lines(preamble)), metrics(code))
        self.assertValidMad32Bf16(code)

    def test_mixed_bfloat_and_float_stays_mad_f32(self):
        """Only both-bfloat multiplicands lower to mad32.bf16; mixed bfloat * float stays mad.f32."""
        body = '''%fa = fpext bfloat %x0 to float
%p = fmul fast float %fa, %x1
%r0 = fadd fast float %p, %x2'''
        text = air.kernel(body, ['bfloat', 'float', 'float'], ['float'])
        code = native_asm(disasm(text))
        self.assertEqual(0, len(mad32_bf16_lines(code)), metrics(code))
        self.assertEqual(1, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))

    def test_packed_bfloat_transitive_pruning_avoids_duplication(self):
        """Packed word shifts/masks that stay alive for a non-bf16 consumer (directly or transitively) are not rewritten."""
        # v1 = x0 << 16 (packed lo), v2 = x1 & 0xffff0000 (packed hi), d = fpext(x2) (direct bf16).
        # fmad_A(v1, d, x3), fmad_B(v1, v2, x3), fmad_C(v2, x4, x3) where x4 is plain float.
        # fmad_C keeps v2 alive -> fmad_B cannot rewrite -> v1 stays alive -> fmad_A must also prune!
        body = '''%v1i = shl i32 %x0, 16
%v1 = bitcast i32 %v1i to float
%v2i = and i32 %x1, -65536
%v2 = bitcast i32 %v2i to float
%d = fpext bfloat %x2 to float
%pa = fmul fast float %v1, %d
%ra = fadd fast float %pa, %x3
%pb = fmul fast float %v1, %v2
%rb = fadd fast float %pb, %x3
%pc = fmul fast float %v2, %x4
%rc = fadd fast float %pc, %x3
%r0 = fadd fast float %ra, %rb
%r1 = fadd fast float %rc, 0.0'''
        text = air.kernel(body, ['i32', 'i32', 'bfloat', 'float', 'float'], ['float', 'float'])
        code = native_asm(disasm(text))
        self.assertEqual(0, len(mad32_bf16_lines(code)), metrics(code))
        self.assertGreaterEqual(len(re.findall(r'\bmad\.f32\b', code)), 3, metrics(code))

    def test_packed_bfloat_used_as_accumulator_prunes(self):
        """Packed widen also consumed as fmad src2 (accumulator) stays alive and prunes the candidate."""
        body = '''%vi = shl i32 %x0, 16
%v = bitcast i32 %vi to float
%p = fmul fast float %v, %v
%r0 = fadd fast float %p, %v'''
        text = air.kernel(body, ['i32'], ['float'])
        code = native_asm(disasm(text))
        self.assertEqual(0, len(mad32_bf16_lines(code)), metrics(code))
        self.assertGreaterEqual(len(re.findall(r'\bmad\.f32\b', code)), 1, metrics(code))

    def test_chained_packed_bfloat_fmad_rewrites_safely(self):
        """Chained fmad1 -> iand(fmad1, 0xffff0000) -> fmad2 re-reads widen's updated word SSA cleanly."""
        body = '''%fa = fpext bfloat %x0 to float
%fb = fpext bfloat %x1 to float
%q1 = fmul fast float %fa, %fb
%s1 = fadd fast float %q1, %x2
%s1i = bitcast float %s1 to i32
%hi = and i32 %s1i, -65536
%hf = bitcast i32 %hi to float
%fc = fpext bfloat %x3 to float
%q2 = fmul fast float %hf, %fc
%r0 = fadd fast float %q2, %x4'''
        text = air.kernel(body, ['bfloat', 'bfloat', 'float', 'bfloat', 'float'], ['float'])
        code = native_asm(disasm(text))
        self.assertEqual(2, len(mad32_bf16_lines(code)), metrics(code))
        self.assertEqual(0, len(re.findall(r'\bmad\.f32\b', code)), metrics(code))
        self.assertValidMad32Bf16(code)


if __name__ == '__main__':
    unittest.main()
