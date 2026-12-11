import json
import random
from pathlib import Path


def generate_digital_logic(rng: random.Random, count: int = 60) -> list[dict]:
    tasks = []
    gates = {
        "AND": lambda x, y: x & y,
        "OR": lambda x, y: x | y,
        "XOR": lambda x, y: x ^ y,
        "NAND": lambda x, y: 1 - (x & y),
        "NOR": lambda x, y: 1 - (x | y),
    }
    gate_names = list(gates.keys())

    for i in range(1, count + 1):
        mode = i % 3
        if mode == 1:
            a, b, c = [rng.randint(0, 1) for _ in range(3)]
            g1, g2 = rng.choice(gate_names), rng.choice(gate_names)
            x = gates[g1](a, b)
            q = gates[g2](x, c)
            task_text = (
                f"A 2-stage digital logic circuit takes binary inputs A={a}, B={b}, and C={c}. "
                f"Inputs A and B feed into a 2-input {g1} gate to produce intermediate signal X. "
                f"Signals X and C then feed into a 2-input {g2} gate to produce final output Q. "
                f"Determine the exact binary value (0 or 1) of Q."
            )
            ans = str(q)
        elif mode == 2:
            val = rng.randint(17, 250)
            shift = rng.randint(1, 3)
            mask = rng.choice([0x0F, 0x3F, 0x55, 0xAA])
            res = ((val << shift) ^ mask) & 0xFF
            task_text = (
                f"Compute the 8-bit unsigned integer result of ((0x{val:02X} << {shift}) XOR 0x{mask:02X}) & 0xFF "
                f"in decimal."
            )
            ans = str(res)
        else:
            x = rng.randint(-64, 63)
            y = rng.randint(-64, 63)
            raw = (x + y) & 0xFF
            signed = raw - 256 if raw >= 128 else raw
            task_text = (
                f"Two 8-bit two's-complement signed integers A={x} and B={y} are added with wrap-around. "
                f"What is the resulting 8-bit signed decimal value?"
            )
            ans = str(signed)

        tasks.append({
            "id": f"logic_{i:03d}",
            "domain": "digital_logic",
            "task": task_text,
            "expected_answer": ans,
            "tolerance": 0.0,
        })
    return tasks


def generate_analog_circuits(rng: random.Random, count: int = 60) -> list[dict]:
    tasks = []
    for i in range(1, count + 1):
        mode = i % 4
        if mode == 1:
            vin = rng.choice([5.0, 9.0, 12.0, 15.0, 24.0])
            r1 = rng.choice([1.0, 2.2, 3.3, 4.7, 10.0])  # kOhm
            r2 = rng.choice([1.0, 2.2, 4.7, 6.8, 10.0])  # kOhm
            rload = rng.choice([10.0, 22.0, 47.0])       # kOhm
            r_par = (r2 * rload) / (r2 + rload)
            vout = round(vin * (r_par / (r1 + r_par)), 3)
            task_text = (
                f"A resistive voltage divider has Vin = {vin} V, series resistor R1 = {r1} kOhm, "
                f"and shunt resistor R2 = {r2} kOhm connected in parallel with a load RL = {rload} kOhm. "
                f"Calculate Vout in Volts (round to 3 decimal places)."
            )
            ans = f"{vout:.3f}"
        elif mode == 2:
            r_kohm = rng.choice([1.5, 2.2, 4.7, 10.0, 22.0])
            c_nf = rng.choice([10.0, 22.0, 47.0, 100.0, 220.0])
            tau_ms = round(r_kohm * c_nf * 1e-3, 4)
            task_text = (
                f"An RC low-pass filter uses R = {r_kohm} kOhm and C = {c_nf} nF. "
                f"Calculate the time constant tau in milliseconds (ms) (round to 4 decimal places)."
            )
            ans = f"{tau_ms:.4f}"
        elif mode == 3:
            vin = rng.choice([-1.5, -0.8, 0.5, 1.2, 2.0])
            rin = rng.choice([2.0, 5.0, 10.0])
            rf = rng.choice([15.0, 22.0, 47.0, 100.0])
            vout = round(-(rf / rin) * vin, 3)
            task_text = (
                f"An ideal inverting operational amplifier has Rin = {rin} kOhm, feedback resistor Rf = {rf} kOhm, "
                f"and input voltage Vin = {vin} V. Calculate Vout in Volts (round to 3 decimal places)."
            )
            ans = f"{vout:.3f}"
        else:
            ic_ma = rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 4.0])
            beta = rng.choice([80, 100, 120, 150, 200])
            vt_mv = 25.0
            gm_ms = ic_ma / (vt_mv * 1e-3)
            r_pi_ohm = round((beta / gm_ms) * 1000.0, 2)
            task_text = (
                f"A BJT operates in the forward-active region with collector current IC = {ic_ma} mA, "
                f"current gain beta = {beta}, and thermal voltage VT = 25 mV. "
                f"Calculate the small-signal input resistance r_pi in Ohms (round to 2 decimal places)."
            )
            ans = f"{r_pi_ohm:.2f}"

        tasks.append({
            "id": f"circuit_{i:03d}",
            "domain": "analog_circuits",
            "task": task_text,
            "expected_answer": ans,
            "tolerance": 0.01,
        })
    return tasks


def generate_cpp_execution(rng: random.Random, count: int = 60) -> list[dict]:
    tasks = []
    for i in range(1, count + 1):
        mode = i % 3
        if mode == 1:
            n = rng.randint(5, 12)
            step = rng.randint(2, 4)
            init = rng.randint(1, 10)
            acc = init
            for k in range(1, n + 1, step):
                acc += (k * 2) if (k % 2 == 0) else (-k)
            code = (
                f"int acc = {init};\n"
                f"for (int k = 1; k <= {n}; k += {step}) {{\n"
                f"    acc += (k % 2 == 0) ? (k * 2) : (-k);\n"
                f"}}"
            )
            task_text = f"What is the final integer value of `acc` after executing:\n```cpp\n{code}\n```"
            ans = str(acc)
        elif mode == 2:
            arr = [rng.randint(2, 15) for _ in range(5)]
            idx = rng.randint(1, 3)
            val = arr[idx + 1] * 2 - arr[idx - 1]
            arr_str = ", ".join(map(str, arr))
            code = (
                f"int a[5] = {{{arr_str}}};\n"
                f"int *p = a + {idx};\n"
                f"int res = (*(p + 1)) * 2 - (*(p - 1));"
            )
            task_text = f"What is the integer value of `res` after executing:\n```cpp\n{code}\n```"
            ans = str(val)
        else:
            x = rng.randint(10, 60)
            rounds = rng.randint(3, 6)
            cur = x
            for _ in range(rounds):
                cur = (cur >> 1) + 3 if (cur & 1) else (cur + 5)
            code = (
                f"int x = {x};\n"
                f"for (int i = 0; i < {rounds}; ++i) {{\n"
                f"    x = (x & 1) ? ((x >> 1) + 3) : (x + 5);\n"
                f"}}"
            )
            task_text = f"What is the final integer value of `x` after executing:\n```cpp\n{code}\n```"
            ans = str(cur)

        tasks.append({
            "id": f"cpp_{i:03d}",
            "domain": "cpp_execution",
            "task": task_text,
            "expected_answer": ans,
            "tolerance": 0.0,
        })
    return tasks


def generate_signals_and_systems(rng: random.Random, count: int = 60) -> list[dict]:
    tasks = []
    for i in range(1, count + 1):
        mode = i % 3
        if mode == 1:
            len_x = rng.randint(4, 16)
            len_h = rng.randint(3, 12)
            conv_len = len_x + len_h - 1
            task_text = (
                f"A finite discrete-time sequence x[n] of length {len_x} is linearly convolved with "
                f"an impulse response h[n] of length {len_h}. What is the exact sample length of y[n] = x[n] * h[n]?"
            )
            ans = str(conv_len)
        elif mode == 2:
            f1 = rng.choice([150, 250, 400, 600, 800])
            f2 = rng.choice([1200, 1800, 2400, 3500, 4200])
            nyquist = 2 * max(f1, f2)
            task_text = (
                f"A continuous-time signal is x(t) = 3*cos(2*pi*{f1}*t) + 1.5*sin(2*pi*{f2}*t). "
                f"What is the minimum Nyquist sampling rate fs in Hz required to avoid aliasing?"
            )
            ans = str(nyquist)
        else:
            fs = rng.choice([8000, 16000, 32000, 48000])
            n_fft = rng.choice([256, 512, 1024, 2048])
            df = round(fs / n_fft, 3)
            task_text = (
                f"An N = {n_fft}-point DFT is computed on a signal sampled at fs = {fs} Hz. "
                f"Calculate the frequency bin spacing delta_f in Hz (round to 3 decimal places)."
            )
            ans = f"{df:.3f}"

        tasks.append({
            "id": f"sig_{i:03d}",
            "domain": "signals_and_systems",
            "task": task_text,
            "expected_answer": ans,
            "tolerance": 0.01,
        })
    return tasks


def main():
    rng = random.Random(42)
    out_path = Path("data/raw/dataset.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_tasks = (
        generate_digital_logic(rng, 60)
        + generate_analog_circuits(rng, 60)
        + generate_cpp_execution(rng, 60)
        + generate_signals_and_systems(rng, 60)
    )

    out_path.write_text(json.dumps(all_tasks, indent=2), encoding="utf-8")
    print(f"Successfully wrote {len(all_tasks)} parametric tasks to {out_path}")


if __name__ == "__main__":
    main()
