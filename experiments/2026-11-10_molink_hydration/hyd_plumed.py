"""The hydration CV (contract §1.4) as a PLUMED 2.10 input built from matrix actions (PLUMED has no hydration CV):

  <lab>_cm   CONTACT_MATRIX GROUPA=solvent GROUPB=solute SWITCH={CUSTOM FUNC=S(x2) R_0=1 D_MAX=r_off NOSTRETCH}
             S = 1 - t^3 (10 - 15 t + 6 t^2), t = min(1, max(0, (x2 - r_on^2) / (r_off^2 - r_on^2))), x2 = r^2 (nm^2);
             exactly 0 for r >= r_off, so D_MAX = r_off drops nothing (compact support; PLUMED may use linked cells)
  <lab>_lq   CUSTOM log(max(1 - S, 1e-30))          (= backends/torch/hydration.py: log of q floored at Q_FLOOR)
  <lab>_row  MATRIX_VECTOR_PRODUCT with ONES        (per solvent atom: sum_j log q_ij)
  <lab>_v    CUSTOM 1 - exp(x)                       (per solvent atom: 1 - prod_j q_ij)
  <lab>      SUM                                      (N)
Atom indices 0-based here, 1-based in PLUMED. PBC: CONTACT_MATRIX's default (minimum image) unless nopbc.
"""


def hydration_lines(lab: str, solvent, solute, r_on: float, r_off: float, nopbc: bool = False) -> list:
    on2, w2 = r_on * r_on, r_off * r_off - r_on * r_on
    t = f"min(1,max(0,(x2-{on2!r})/{w2!r}))"
    func = f"1-{t}^3*(10-15*{t}+6*{t}^2)"
    ga = ",".join(str(i + 1) for i in solvent)
    gb = ",".join(str(i + 1) for i in solute)
    np_ = " NOPBC" if nopbc else ""
    return [f"{lab}_cm: CONTACT_MATRIX GROUPA={ga} GROUPB={gb} SWITCH={{CUSTOM FUNC={func} R_0=1 D_MAX={r_off!r} "
            f"NOSTRETCH}}{np_}",
            f"{lab}_lq: CUSTOM ARG={lab}_cm FUNC=log(max(1-x,1e-30)) PERIODIC=NO",
            f"{lab}_ones: ONES SIZE={len(solute)}",
            f"{lab}_row: MATRIX_VECTOR_PRODUCT ARG={lab}_lq,{lab}_ones",
            f"{lab}_v: CUSTOM ARG={lab}_row FUNC=1-exp(x) PERIODIC=NO",
            f"{lab}: SUM ARG={lab}_v PERIODIC=NO"]


def hydration_restraint_input(cases, print_file: str | None = "COLVAR") -> str:
    """cases: list of (label, solvent, solute, r_on, r_off, at, kappa). One RESTRAINT per CV; optional PRINT."""
    lines = []
    for lab, sv, su, on, off, at, kap in cases:
        lines += hydration_lines(lab, sv, su, on, off)
        lines.append(f"{lab}_b: RESTRAINT ARG={lab} AT={at!r} KAPPA={kap!r}")
    if print_file:
        labs = [c[0] for c in cases]
        lines.append(f"PRINT ARG={','.join(labs)},{','.join(l + '_b.bias' for l in labs)} FILE={print_file} "
                     "FMT=%.15e")
    return "\n".join(lines) + "\n"
