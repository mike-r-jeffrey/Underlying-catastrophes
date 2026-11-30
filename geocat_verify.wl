(* ::Package:: *)

(* ::Title:: *)
(*A catastrophe theory of vector fields: verification of Appendix A*)


(* ::Text:: *)
(*Companion to M. R. Jeffrey and P. C. C. R. Pereira, "A catastrophe theory of vector fields". This is the Wolfram Language twin of geocat_verify.py: the same checks, in the same order, with the same identifiers.*)
(**)
(*Every check starts from a general planar field written as in (4.2),*)
(*    f = ( a10 x + a01 y + a20 x^2/2 + a11 x y + a02 y^2/2 + ... ,  b10 x + b01 y + b20 x^2/2 + b11 x y + b02 y^2/2 + ... ),*)
(*with the a_ij, b_ij independent symbols, restricted only by the conditions that define the branch in question. It takes the coordinate change Phi and time rescaling psi printed in the appendix and confirms by exact algebra that the transformation law (4.1),*)
(*    f~(Phi(u)) = psi(u) DPhi(u) f(u),*)
(*holds up to the stated jet, with f~ the germ stated in the paper and its coefficients given by the paper's formulas. Checking the law in this form needs no series inversion, so each PASS is a symbolic proof. The O-branch transformation (A.8)-(A.10) is applied stage by stage, as the appendix describes. Absolute values and signs are split into cases; square roots are positive symbols (e.g. delta = r^2).*)
(**)
(*A second group of checks (M1-M7) applies a completely general M, with nonlinear Phi and non-constant psi, to each normal form and computes the exact factor by which each invariant is multiplied. This shows which quantities are invariant outright (delta, L1, L2), which have an invariant sign (sign T, l1, m1 n1, q_r for even r, det S, K1) and which are invariant only in their vanishing (q1, m1, n1, K2).*)
(**)
(*To run: open this file in Mathematica and choose Run All Code (or evaluate Get["geocat_verify.wl"]), or from a terminal: wolframscript -file geocat_verify.wl. The report is printed; RunGeoCatVerify[] returns a list of {id, status}. RunGeoCatVerify["A5"] runs only the checks whose id starts with A5 (or whose title contains "A5"); RunGeoCatVerify["", True] skips the slowest check, M5.*)
(**)
(*Equation numbers refer to the SIADS version of the paper; the LaTeX label is given with each. Written for Mathematica 11 or later, using only standard functions (Expand, Coefficient, Together, Factor, Inverse, D).*)


(* ::Section:: *)
(*How to read a check*)


(* ::Text:: *)
(*Each check is two pieces of code: addCheck[id, title, refs] registers it, where refs gives the equations it tests with their LaTeX labels in brackets, and test[id] := ... computes True (PASS) or False (FAIL). Check A2.1 is annotated line by line; in outline, a transformation check reads*)
(*    f = field[m, {"a10" -> ..., ...}]        the general field (4.2) to order m; the rules impose the branch conditions (in A2.1, a10 = eta a01 and b10 = eta b01, so det Df = 0), and every other a_ij, b_ij is a free symbol*)
(*    {Phi, psi} = ...                         the coordinate change and time rescaling, typed in from the appendix*)
(*    g = {...}                                the normal form claimed, with its coefficient from the paper's formula*)
(*    zeroQ[lawResidual[g, f, Phi, psi, m]]    the m-jet of g(Phi(u)) - psi(u) DPhi(u) f(u) is identically zero, i.e. the law (4.1) holds and M takes f to g up to order m*)
(*    Table[..., {s, {1, -1}}]                 an absolute value |X| is handled by checking |X| = s X for both s*)
(**)
(*Comparisons are made with eqQ[a, b], zeroExprQ[e], nonzeroQ[e] and zeroQ[R]. When one fails it records the comparison as written in the check, the loop case (e.g. s = -1) and what did not cancel (the difference a - b, factored where that is cheap, or the lowest-order terms of the residual), and RunGeoCatVerify prints this under the FAIL. For example, the first equality of (4.11) once read q1 = 1/2 a01^2 T B_{2,1}, without its factor 1/b01, and check A2.8 then reported*)
(*    failed at  eqQ[q1Formula[gpars], (1/2)*a01^2*(eta*a01 + b01)*bb[[1]]]*)
(*      lhs - rhs = (a01^2*(-1 + b01)*(a01*eta + b01)*( ... ))/2*)
(*where the factor (-1 + b01) shows that the two sides differ by a factor of b01. To add a check of your own, copy the template in the section Check registry.*)


BeginPackage["GeoCatVerify`"];

RunGeoCatVerify::usage = "RunGeoCatVerify[] runs every check and prints a report; RunGeoCatVerify[\"text\"] runs only checks whose id starts with text (e.g. \"A5\") or whose title contains it; RunGeoCatVerify[\"\", True] skips the slow check M5. Returns a list of {id, status}.";

Begin["`Private`"];


(* ::Section:: *)
(*Jet engine*)


(* ::Text:: *)
(*Jets are polynomials in x, y whose coefficients are rational functions of the parameters. All symbols live in this private context, so nothing collides with definitions in your session.*)


ctx = "GeoCatVerify`Private`";
sym[name_String] := Symbol[ctx <> name];

(* m-jet: drop all terms of total degree > m *)
jet[e_, m_] := Module[{p = Expand[e]},
   Sum[Coefficient[Coefficient[p, x, i], y, j] x^i y^j, {i, 0, m}, {j, 0, m - i}]];

compose[p_, U_List, m_] := jet[p /. {x -> U[[1]], y -> U[[2]]}, m];
jac[F_List] := Table[D[F[[k]], v], {k, 2}, {v, {x, y}}];      (* rows = components *)
swap[p_] := p /. {x -> y, y -> x};
linearPart[F_List] := Table[{Coefficient[jet[F[[k]], 1], x], Coefficient[jet[F[[k]], 1], y]}, {k, 2}];

(* m-jet of  g(Phi(u)) - psi(u) DPhi(u) f(u),  which vanishes iff  M f = g  up to the m-jet *)
lawResidual[g_List, f_List, Phi_List, psi_, m_] :=
  jet[#, m] & /@ ((g /. {x -> Phi[[1]], y -> Phi[[2]]}) - psi jac[Phi].f);

(* m-jet of Phi^{-1}, by fixed-point iteration  u = A^{-1}(x - nonlinear(u)) *)
inverseMap[Phi_List, m_] := Module[{A, Ai, nl, U, X = {x, y}},
   A = linearPart[Phi]; Ai = Inverse[A];
   nl = Phi - (A.X);
   U = Ai.X;
   Do[U = jet[#, m] & /@ (Ai.(X - (compose[#, U, m] & /@ nl))), {m - 1}];
   U];

(* m-jet of  M f = (psi DPhi f) o Phi^{-1} *)
applyM[f_List, Phi_List, psi_, m_] := Module[{G, U},
   G = jet[#, m] & /@ (psi jac[Phi].f);
   U = inverseMap[Phi, m];
   compose[#, U, m] & /@ G];

(* a field written as in (4.2); vals fixes some coefficients, e.g. {"b01" -> -a10} *)
valOf[name_String, vals_List] := Replace[name, Append[vals, s_String :> sym[s]]];
field[m_, vals_List, A_String: "a", B_String: "b"] := Module[{f1 = 0, f2 = 0, j},
   Do[j = n - i;
    f1 += valOf[A <> ToString[i] <> ToString[j], vals] x^i y^j/(i! j!);
    f2 += valOf[B <> ToString[i] <> ToString[j], vals] x^i y^j/(i! j!),
    {n, 1, m}, {i, n, 0, -1}];
   {f1, f2}];

(* coefficient of a jet in the convention of (4.2): a_ij = (i! j!) [x^i y^j] F_1 *)
coef[F_List, name_String] := Module[{k, i, j},
   k = If[StringTake[name, 1] === "a", 1, 2];
   i = ToExpression[StringTake[name, {2}]]; j = ToExpression[StringTake[name, {3}]];
   Coefficient[Coefficient[Expand[F[[k]]], x, i], y, j] i! j!];
coefFn[F_List] := Function[name, coef[F, name]];


(* ::Section:: *)
(*Comparisons that explain themselves*)


(* ::Text:: *)
(*Every comparison inside a check is made with eqQ[a, b], zeroExprQ[e], nonzeroQ[e] or zeroQ[R]. Each returns True or False, but when the answer is not the one the paper claims it also records the comparison as written in the check, the loop case (e.g. s = -1) and what failed to cancel: the difference a - b, factored when that is cheap, or the lowest-order terms of a residual. RunGeoCatVerify prints these records under any check that FAILs.*)


diag = {};                                                 (* records for the check currently running *)

(* exact zero test for rational functions: bring to one fraction and expand the numerator *)
isZero[e_] := Expand[Numerator[Together[e]]] === 0;

shortStr[s_String, n_: 300] := If[StringLength[s] <= n, s,
   StringTake[s, n] <> " ...  [" <> ToString[StringLength[s]] <> " characters in all]"];
plainStr[e_] := StringReplace[ToString[e, InputForm], {ctx -> "", "GeoCatVerify`" -> ""}];   (* drop context names *)
niceStr[e_] := Module[{t = Together[e]}, shortStr[plainStr[If[LeafCount[t] < 400, Factor[t], t]]]];
codeOf[h_] := Module[{s = plainStr[h]},
   s = StringReplace[s, RegularExpression["\\$[0-9]+"] -> ""];       (* undo Module's renaming of local variables *)
   shortStr[If[prefixQ[s, "HoldForm["], StringTake[s, {10, -2}], s], 160]];
loopCase[] := Module[{l = Cases[{{"s", s}, {"sg", sg}, {"s4", s4}, {"s6", s6}, {"sD", sD}, {"case", case}, {"k", k}, {"r", r}},
      {nm_, v_?NumberQ} :> nm <> " = " <> ToString[v]]},
   StringJoin[Table[If[i > 1, ", ", ""] <> l[[i]], {i, Length[l]}]]];
record[code_, lines_List] := (AppendTo[diag, {codeOf[code], loopCase[], lines}]; False);

(* the kmax lowest-order terms of a jet in x, y, as "[x^i y^j]  coefficient" *)
jetTerms[p0_, kmax_: 3] := Module[{p = Expand[p0], deg, ts},
   deg = Max[0, Exponent[p, x]] + Max[0, Exponent[p, y]];
   ts = Select[Flatten[Table[{i, n - i, Coefficient[Coefficient[p, x, i], y, n - i]}, {n, 0, deg}, {i, n, 0, -1}], 1],
     !isZero[#[[3]]] &];
   Join[Table["    [x^" <> ToString[t[[1]]] <> " y^" <> ToString[t[[2]]] <> "]  " <> niceStr[t[[3]]],
     {t, Take[ts, Min[kmax, Length[ts]]]}],
    If[Length[ts] > kmax, {"    ... and " <> ToString[Length[ts] - kmax] <> " more nonzero terms"}, {}]]];

(* the comparisons; HoldAll lets a failure quote the comparison as it is written in the check *)
SetAttributes[{eqQ, zeroExprQ, nonzeroQ, zeroQ}, HoldAll];
eqQ[a_, b_] := With[{d = a - b}, isZero[d] || record[HoldForm[eqQ[a, b]], {"lhs - rhs = " <> niceStr[d]}]];
zeroExprQ[e_] := With[{v = e}, isZero[v] || record[HoldForm[zeroExprQ[e]], {"value = " <> niceStr[v]}]];
nonzeroQ[e_] := With[{v = e}, !isZero[v] ||
    record[HoldForm[nonzeroQ[e]], {"expected a nonzero quantity, but it vanishes identically"}]];
zeroQ[R_] := With[{v = R}, Module[{bad = Select[Range[Length[v]], !isZero[v[[#]]] &]},     (* R: a list, usually a residual *)
    bad === {} || record[HoldForm[zeroQ[R]], Flatten[Table[
        Prepend[jetTerms[v[[cpt]]], "component " <> ToString[cpt] <> " of the residual does not vanish; lowest-order terms:"],
        {cpt, bad}]]]]];


(* ::Section:: *)
(*Check registry*)


checks = {};
addCheck[id_, title_, refs_, note_: "", slow_: False] := AppendTo[checks, {id, title, refs, note, slow}];


(* ::Text:: *)
(*Adding a check. Copy the template below into the relevant section, remove the outer comment marks, give it a new id, and run it on its own with RunGeoCatVerify["A9.1"]. The symbols of the problem (a10, b02, lam, rho, ...) are simply used by name: they live in this package's private context, so nothing in your session interferes.*)
(**)
(*Practicalities. A square root becomes a positive symbol: write delta = r^2 and use r. An absolute value becomes a table, Table[..., {s, {1, -1}}] with |X| = s X. Give Module variables names that differ from the symbols of the problem (write rh, not rho). Compare with eqQ, zeroQ, zeroExprQ and nonzeroQ rather than === or ==, so that a FAIL explains itself. When the normal form is not known in advance, applyM[f, Phi, psi, m] computes M f itself and coefFn[F] reads off its a_ij, b_ij in the convention of (4.2) (see the M checks).*)


(*
addCheck["A9.1", "one line saying what the paper claims", "(equation numbers) [LaTeX labels]"];
     (* an optional fourth argument is a note, which marks the title with * and is printed at the end *)
test["A9.1"] := Module[{f, Phi, psi, g},
   f = field[2, {"b01" -> -a10}];             (* (4.2) to order 2; the rules impose the branch conditions *)
   Phi = {x + ..., a10 x + a01 y + ...};      (* the paper's coordinate change *)
   psi = 1 + ... x;                           (* its time rescaling (1 if there is none) *)
   g = {y + ..., ...};                        (* the normal form it claims *)
   zeroQ[lawResidual[g, f, Phi, psi, 2]] &&   (* the law (4.1), up to the 2-jet *)
    eqQ[myFormula[...], expected]];           (* any further identity *)
*)


(* ::Section:: *)
(*A.1  G and I 1-jets*)


addCheck["A1.1", "G-branch 1-jet from a general f",
  "(A.2)->(4.5) [G0trans->Gjet]; det DPhi(0) = (A.3) [G0transcon]"];
test["A1.1"] := Module[{f, tt, dd, Phi},
   f = field[1, {}];
   tt = a10 + b01; dd = a10 b01 - a01 b10;
   Phi = {c10 x + c01 y, (a10 x + a01 y) c10 + (b10 x + b01 y) c01};
   zeroQ[lawResidual[{y, -dd x + tt y}, f, Phi, 1, 1]] &&
    eqQ[Det[linearPart[Phi]], a01 c10^2 + (b01 - a10) c10 c01 - b10 c01^2]];

addCheck["A1.2", "rescaling (x,y,t)->(x/|T|,y,t/|T|) gives the G0 1-jet, both signs of T",
  "(4.5)->(4.7) [Gjet->G0jet], delta = D/T^2"];
test["A1.2"] := And @@ Table[
    zeroQ[lawResidual[{y, -dd/tt^2 x + s y}, {y, -dd x + tt y}, {s tt x, y}, 1/(s tt), 1]], {s, {1, -1}}];

addCheck["A1.3", "I+ : Df = alpha*Id, time rescaling psi = 1/|alpha| gives +-(x,y)",
  "(4.8) [Ijet], proof of Prop 4.6"];
test["A1.3"] := And @@ Table[
    zeroQ[lawResidual[{s x, s y}, {al x, al y}, {x, y}, 1/(s al), 1]], {s, {1, -1}}];

addCheck["A1.4", "I- : (A.4) gives (y, x) when tr Df = 0, [Df]^2 = alpha^2 Id, a01 != 0",
  "(A.4)->(4.8) [Itrans->Ijet]; det DPhi(0) = |alpha| a01"];
test["A1.4"] := Module[{f, Phi},       (* al = |alpha| > 0 with alpha^2 = a10^2 + a01 b10 *)
   f = field[1, {"b01" -> -a10, "b10" -> (al^2 - a10^2)/a01}];
   Phi = {al x, a10 x + a01 y};
   zeroQ[lawResidual[{y, x}, f, Phi, 1/al, 1]] && eqQ[Det[linearPart[Phi]], al a01]];

addCheck["A1.5", "I- with a01 = 0 != b10: (A.4) after the exchange (A.1)",
  "(A.4)+(A.1) [Itrans, swap]"];
test["A1.5"] := And @@ Table[Module[{f, Phip},
     f = field[1, {"a01" -> 0, "b01" -> -a10}];
     Phip = {s a10 x, -a10 x + b10 y};       (* (A.4) built from the swapped coefficients, |alpha| = s a10 *)
     zeroQ[lawResidual[{y, x}, f, swap /@ Phip, 1/(s a10), 1]]], {s, {1, -1}}];

addCheck["A1.6", "I- with a01 = b10 = 0, alpha = a10 = -b01: (A.5) gives (y, x), both signs of alpha",
  "(A.5)->(4.8) [Itrans00->Ijet]"];
test["A1.6"] := And @@ Table[Module[{alp = s pp},          (* |alpha| = pp > 0 *)
     zeroQ[lawResidual[{y, x}, {alp x, -alp y}, {pp (x + y), alp (x - y)}, 1/pp, 1]]], {s, {1, -1}}];


(* ::Section:: *)
(*A.2  G 2-jet (fold)*)


(* ::Text:: *)
(*(4.10): q1 = -1/2 a01^3 T Q(-chi, eta), chi = b01/a01, eta = a10/a01, T = a10 + b01, with Q(u, v) = (a20 u + b20) - (eta + v)(a11 u + b11) - (eta^2 chi/u)(a02 u + b02). Q is only ever evaluated at u = eta or u = -chi, where eta^2 chi/u equals eta chi or -eta^2 (the note after (4.10)). In code this cancellation MUST be done, by expanding in the a_ij, b_ij, before any values are substituted: evaluated literally, eta^2 chi/u is 0/0 at u = eta when a10 = 0, and at u = -chi when b01 = 0, and both are legitimate G-cases. qPaper is the literal definition, kept only so that check A2.1 can confirm it agrees with the expanded forms; qAtEta and qAtMchi are those expanded forms, and are what every other check uses.*)


(* P = {a01, b01, eta, a20, a11, a02, b20, b11, b02} *)
qPaper[P_List, u_, v_] := Module[{ch = P[[2]]/P[[1]], et = P[[3]]},
   (P[[4]] u + P[[7]]) - (et + v) (P[[5]] u + P[[8]]) - et^2 ch/u (P[[6]] u + P[[9]])];
qAtEta[P_List, v_] := Module[{ch = P[[2]]/P[[1]], et = P[[3]]},
   (et P[[4]] + P[[7]]) - (et + v) (et P[[5]] + P[[8]]) - et ch (et P[[6]] + P[[9]])];
qAtMchi[P_List] := Module[{ch = P[[2]]/P[[1]], et = P[[3]]},
   (P[[7]] - P[[4]] ch) - 2 et (P[[8]] - P[[5]] ch) + et^2 (P[[9]] - P[[6]] ch)];
q1Formula[P_List] := -1/2 P[[1]]^3 (P[[3]] P[[1]] + P[[2]]) qAtMchi[P];

(* (A.6), with Q(u,v), chi, eta from (4.10); |T| = s T. Returns {Phi, psi}. *)
gtrans1[P_List, s_] := Module[{u01 = P[[1]], u02 = P[[6]], u11 = P[[5]], v02 = P[[9]], et = P[[3]], tt, aT, ch, pre},
   tt = et u01 + P[[2]]; aT = s tt; ch = P[[2]]/u01;
   pre = 1/(u01^2 aT^3);
   {{(x + 1/2 (u01 qAtEta[P, -ch]/tt^2 + (u02 ch - 2 u11 - v02)/(2 u01)) x^2 - u02/(2 u01) x y) pre,
     (et u01 x + u01 y + u01 qAtEta[P, et]/(2 tt) x^2 - (u02 et + v02)/2 x y) pre/aT},
    1/aT - u01 qAtEta[P, -ch]/aT^3 x}];

gpars = {a01, b01, eta, a20, a11, a02, b20, b11, b02};

addCheck["A2.1", "fold 2-jet (y + q1 x^2, +-y) from a general f with det Df = 0 != tr Df, a01 != 0",
  "(A.6)->(4.9) with q1 from (4.10) [Gtrans1->G1, Gq1]"];
(* This check is annotated line by line, as a guide to reading the others. *)
test["A2.1"] := Module[{f, q1, ch = b01/a01, ok},
   (* (1) The symbols. a01, b01, eta, a20, ..., b02 (the list gpars) are free, so everything below holds for
      all values of them at once. On the G-branch det Df(0,0) = 0, so the first column of Df is eta times
      the second: a10 = eta a01 and b10 = eta b01. ch is chi, as defined with (4.10). *)
   (* (2) Q(u, v) of (4.10), typed in literally (qPaper), agrees with the expanded forms the code uses. *)
   ok = eqQ[qPaper[gpars, -ch, eta], qAtMchi[gpars]] && eqQ[qPaper[gpars, eta, -ch], qAtEta[gpars, -ch]] &&
     eqQ[qPaper[gpars, eta, eta], qAtEta[gpars, eta]] &&
     eqQ[q1Formula[gpars], -1/2 a01^3 (eta a01 + b01) qPaper[gpars, -ch, eta]];
   (* (3) The general field (4.2) to second order, with the branch condition imposed: the rules fix a10 and
      b10, and every other a_ij, b_ij is the symbol of that name. *)
   f = field[2, {"a10" -> eta a01, "b10" -> eta b01}];
   (* (4) The coefficient the paper claims, from its own formula (4.10). *)
   q1 = q1Formula[gpars];
   (* (5) |T| appears in (A.6), so both signs of T = tr Df(0,0) = eta a01 + b01 are checked: |T| = s T.
      gtrans1 returns {Phi, psi} of (A.6), typed in from the appendix; the normal form (4.9) is
      g = (y + q1 x^2, s y), its +-y being sign(T) y. *)
   ok && And @@ Table[Module[{tr = gtrans1[gpars, s]},
      (* (6) The proof: the 2-jet of g(Phi(u)) - psi(u) DPhi(u) f(u) vanishes identically, so the law (4.1)
         holds and M = (Phi, psi) takes f to g up to second order. Were it not so, RunGeoCatVerify would
         print the terms of this residual that survive. *)
      zeroQ[lawResidual[{y + q1 x^2, s y}, f, tr[[1]], tr[[2]], 2]]], {s, {1, -1}}]];

addCheck["A2.2", "(A.6) and (4.10) also hold when b01 = 0 or a10 = 0, with eta^2 chi/u expanded as noted after (4.10)",
  "(A.6)->(4.9), (4.10) and the note after it [Gtrans1, Gq1]"];
(* Df = [[a10, a01], [0, 0]] (b01 = 0) and [[0, a01], [0, b01]] (a10 = 0). qAtEta and qAtMchi are the
   expanded forms, so substituting the zero is safe; qPaper would divide by zero here. *)
test["A2.2"] := And @@ Flatten[Table[Module[{P, f, q1},
      P = ReplacePart[gpars, k -> 0];
      f = field[2, {"a10" -> P[[3]] a01, "b10" -> P[[3]] P[[2]], "b01" -> P[[2]]}];
      q1 = q1Formula[P];
      Table[Module[{tr = gtrans1[P, s]}, zeroQ[lawResidual[{y + q1 x^2, s y}, f, tr[[1]], tr[[2]], 2]]], {s, {1, -1}}]],
     {k, {2, 3}}]];                           (* k = 2: b01 = 0;  k = 3: eta = 0 *)

addCheck["A2.3", "a01 = 0 != b10: (A.6) after the exchange (A.1), both sub-cases",
  "(A.6)+(A.1) [Gtrans1, swap]; the swap a_ij <-> b_ji after (4.10)"];
test["A2.3"] := And @@ Flatten[Table[Module[{va10, vb01, f, pp, q1},
      {va10, vb01} = If[case === 1, {0, b01}, {a10, 0}];    (* rank one with a01 = 0: a10 b01 = 0 *)
      f = field[2, {"a01" -> 0, "a10" -> va10, "b01" -> vb01}];
      (* swapped coefficients a'_ij = b_ji, b'_ij = a_ji:  (a'01, b'01, eta', a'20, a'11, a'02, b'20, b'11, b'02) *)
      pp = {b10, va10, vb01/b10, b02, b11, b20, a02, a11, a20};
      q1 = q1Formula[pp];
      Table[Module[{tr = gtrans1[pp, s]},
        zeroQ[lawResidual[{y + q1 x^2, s y}, f, swap /@ tr[[1]], swap[tr[[2]]], 2]]], {s, {1, -1}}]],
     {case, {1, 2}}]];

(* (A.7), with s = sign(b01); returns {Phi, psi, q1 = a20/(2|b01|)} *)
a7[u01_, u20_, u11_, u02_, v20_, v11_, v02_, s_] := Module[{ab = s u01},
   {{x + y + (1/u01) ((u20 - u11) x y + 1/4 (u20 - u02 - 2 v02) y^2),
     (1/ab) (u01 y + 1/2 v20 x^2 - 1/2 v02 y^2)}, (1/ab) (1 - v11/u01 x), u20/(2 ab)}];

addCheck["A2.4", "a01 = b10 = 0, b01 != 0: (A.7) gives (4.9) with q1 = a20/(2|b01|)",
  "(A.7)->(4.9) [unlabelled, after Gtrans1]"];
test["A2.4"] := Module[{f},
   f = field[2, {"a10" -> 0, "a01" -> 0, "b10" -> 0}];
   And @@ Table[Module[{tr = a7[b01, a20, a11, a02, b20, b11, b02, s]},
      zeroQ[lawResidual[{y + tr[[3]] x^2, s y}, f, tr[[1]], tr[[2]], 2]] &&
       nonzeroQ[Det[linearPart[tr[[1]]]]]], {s, {1, -1}}]];

addCheck["A2.5", "a01 = b10 = 0 = b01, a10 != 0: (A.7) after the exchange (A.1), q1 = b02/(2|a10|)",
  "(A.7)+(A.1) [swap]; the case b01 = 0 != a10 after (4.10)"];
test["A2.5"] := Module[{f},
   f = field[2, {"a01" -> 0, "b10" -> 0, "b01" -> 0}];
   (* swapped: b'01 = a10, a'20 = b02, a'11 = b11, a'02 = b20, b'20 = a02, b'11 = a11, b'02 = a20 *)
   And @@ Table[Module[{tr = a7[a10, b02, b11, b20, a02, a11, a20, s]},
      eqQ[tr[[3]], b02/(2 s a10)] &&
       zeroQ[lawResidual[{y + tr[[3]] x^2, s y}, f, swap /@ tr[[1]], swap[tr[[2]]], 2]]], {s, {1, -1}}]];

addCheck["A2.6", "q1 is reproduced on the normal form (invariance under repeated M)",
  "(4.10) applied to (4.9) [Gq1, G1]"];
test["A2.6"] := And @@ Table[Module[{c = coefFn[{y + qq x^2, s y}]},
     eqQ[q1Formula[{c["a01"], c["b01"], c["a10"]/c["a01"], c["a20"], c["a11"], c["a02"], c["b20"], c["b11"], c["b02"]}], qq]],
    {s, {1, -1}}];

(* B_{2,1} and B_{2,2} of (6.2) at the origin *)
bTwo[f_List] := Module[{b1, b21, b22, at0},
   b1 = D[f[[1]], x] D[f[[2]], y] - D[f[[1]], y] D[f[[2]], x];
   b21 = D[b1, x] D[f[[2]], y] - D[b1, y] D[f[[2]], x];
   b22 = D[f[[1]], x] D[b1, y] - D[f[[1]], y] D[b1, x];
   at0[e_] := e /. {x -> 0, y -> 0};
   {at0[b21], at0[b22]}];

addCheck["A2.7", "q1 in terms of the catastrophe functions: q1 = -1/2 a01 T B_{2,2}",
  "(4.11) [q1andB], second equality; B from (6.2) [Bcorank1]"];
test["A2.7"] := Module[{f = field[2, {"a10" -> eta a01, "b10" -> eta b01}], bb},
   bb = bTwo[f];
   eqQ[q1Formula[gpars], -1/2 a01 (eta a01 + b01) bb[[2]]]];

addCheck["A2.8", "q1 in terms of the catastrophe functions: q1 = a01^2 T B_{2,1}/(2 b01), and B_{2,1} = -chi B_{2,2}",
  "(4.11) [q1andB], first equality; B from (6.2) [Bcorank1]"];
test["A2.8"] := Module[{f = field[2, {"a10" -> eta a01, "b10" -> eta b01}], bb},
   bb = bTwo[f];
   eqQ[q1Formula[gpars], a01^2 (eta a01 + b01) bb[[1]]/(2 b01)] &&     (* (4.11), first equality (needs b01 != 0) *)
    eqQ[bb[[1]], -(b01/a01) bb[[2]]]];                                 (* so it agrees with the second (check A2.7) *)


(* ::Section:: *)
(*A.3  O 3-jet (Hopf), staged transformation*)


(* (4.20): l1 = (Q3 - Q2/delta)/(6 a01 sqrt(delta)), with sqrt(delta) = r *)
lyapunovL1[a_, d_, r_] := Module[{q3, q2, alpha, beta, bm, av, vBA, cross},
   q3 = a["a01"] (a["a30"] + a["b21"]) - a["b10"] (a["a12"] + a["b03"]) + 2 a["b01"] (a["a21"] + a["b12"]);
   alpha = {a["a10"], a["a01"]}; beta = {a["b10"], a["b01"]};
   bm = {{a["a20"], a["a11"], a["a02"]}, {a["b20"], a["b11"], a["b02"]}};
   av = {-a["a01"], a["a10"], a["b10"]};
   vBA[v_] := v.bm.av;
   cross[u_, v_] := u[[1]] v[[2]] - u[[2]] v[[1]];
   q2 = (a["a11"] + a["b02"]) (vBA[beta] + a["b01"] cross[{a["a20"], a["a11"]}, beta]) +
     (a["a20"] + a["b11"]) (vBA[alpha] + a["a10"] cross[{a["b11"], a["b02"]}, alpha]);
   (q3 - q2/d)/(6 a["a01"] r)];

(* apply (A.8), (A.9), (A.10) in turn to a general 3-jet with tr Df = 0 < det Df = r^2 *)
oChain[] := oChain[] = Module[{d = r^2, vals, f, f1, f2, f3, A, B, phi2, phi3, psi3},
   vals = {"b01" -> -a10, "b10" -> -(d + a10^2)/a01};
   f = field[3, vals];
   f1 = applyM[f, {x, a10 x + a01 y}, 1, 3];                                    (* (A.8) *)
   A = coefFn[f1];
   phi2 = {x - (A["b20"] + 2 (A["a11"] + A["b02"]) d)/(6 d) x^2 + (A["a20"] + A["b11"] - A["a02"] d)/(3 d) x y -
       (2 A["b20"] - (2 A["a11"] - A["b02"]) d)/(6 d^2) y^2,
     y + (A["a20"] - 2 A["b11"] + 2 A["a02"] d)/6 x^2 + (A["b20"] - (A["a11"] + A["b02"]) d)/(3 d) x y +
       (2 A["a20"] + 2 A["b11"] + A["a02"] d)/(6 d) y^2};                           (* (A.9) *)
   f2 = applyM[f1, phi2, 1, 3];
   B = coefFn[f2];
   phi3 = {x - (B["b21"] + (B["a12"] + B["b03"]) d)/(6 d) x^2 y - (B["b30"] - 3 B["a21"] d)/(12 d^2) x y^2 -
       (2 B["b21"] + (B["b03"] - B["a12"]) d)/(12 d^2) y^3,
     y/r + B["b30"]/(6 d r) x^2 y + (2 B["b21"] - (B["a12"] + B["b03"]) d)/(12 d r) x y^2 +
       (B["b30"] + 3 (B["a21"] + B["b12"]) d + B["a03"] d^2)/(24 d^2 r) y^3};       (* (A.10) *)
   psi3 = 1/r + (B["b30"] + (B["b12"] - B["a21"]) d - B["a03"] d^2)/(8 d^2 r) y^2;
   f3 = applyM[f2, phi3, psi3, 3];
   {f1, f2, f3, lyapunovL1[Function[nm, valOf[nm, vals]], d, r], d}];

addCheck["A3.1", "stage (A.8) gives the Jacobian [[0,1],[-delta,0]]", "(A.8) [Otrans1]"];
test["A3.1"] := Module[{c = coefFn[oChain[][[1]]], d = oChain[][[5]]},
   And @@ MapThread[eqQ, {c /@ {"a10", "a01", "b10", "b01"}, {0, 1, -d, 0}}]];

addCheck["A3.2", "stage (A.9) removes every quadratic term", "(A.9) [Otrans2]"];
test["A3.2"] := Module[{c = coefFn[oChain[][[2]]]},
   AllTrue[{"a20", "a11", "a02", "b20", "b11", "b02"}, zeroExprQ[c[#]] &]];

addCheck["A3.3", "stage (A.10) gives (y + l1 x^3, -x) with l1 equal to (4.20)",
  "(A.8)-(A.10)->(4.14), l1 from (4.20) [Otrans3->O3, lyapab]"];
test["A3.3"] := Module[{f3 = oChain[][[3]], l1 = oChain[][[4]]},
   zeroQ[f3 - {y + l1 x^3, -x}]];

addCheck["A3.4", "the derivative form (A.11)-(A.12) of l1 equals (4.20)", "(A.11)-(A.12) [lyap] vs (4.20) [lyapab]"];
test["A3.4"] := Module[{d = r^2, gy, gx, q3, bm, av, vBA, cross, divy, divx, q2, lA11, tr},
   gy = -fx; gx = -(d + fx^2)/fy;              (* tr = 0, delta = Fx Gy - Fy Gx = r^2 *)
   q3 = fy (fxxx + gxxy) - gx (fxyy + gyyy) + 2 gy (fxxy + gxyy);
   bm = {{fxx, fxy, fyy}, {gxx, gxy, gyy}}; av = {-fy, fx, gx};
   vBA[v_] := v.bm.av; cross[u_, v_] := u[[1]] v[[2]] - u[[2]] v[[1]];
   divy = fxy + gyy; divx = fxx + gxy;
   q2 = divy (vBA[{gx, gy}] + gy cross[{fxx, fxy}, {gx, gy}]) + divx (vBA[{fx, fy}] + fx cross[{gxy, gyy}, {fx, fy}]);
   lA11 = (q3 - q2/d)/(6 r fy);
   tr = {"a10" -> fx, "a01" -> fy, "b10" -> gx, "b01" -> gy, "a20" -> fxx, "a11" -> fxy, "a02" -> fyy,
     "b20" -> gxx, "b11" -> gxy, "b02" -> gyy, "a30" -> fxxx, "a21" -> fxxy, "a12" -> fxyy, "a03" -> fyyy,
     "b30" -> gxxx, "b21" -> gxxy, "b12" -> gxyy, "b03" -> gyyy};
   eqQ[lA11, lyapunovL1[Function[nm, nm /. tr], d, r]]];

addCheck["A3.5", "l1 is reproduced on the normal form (invariance under repeated M)", "(4.20) applied to (4.14)"];
test["A3.5"] := eqQ[lyapunovL1[coefFn[{y + ll x^3, -x}], 1, 1], ll];


(* ::Section:: *)
(*A.4  N 2-jet (nilpotent)*)


m1n1[a_] := Module[{u10 = a["a10"], u01 = a["a01"]},
   {1/2 (a["a20"] u10 u01^2 - 2 a["a11"] u10^2 u01 + a["a02"] u10^3 + a["b20"] u01^3 -
        2 a["b11"] u10 u01^2 + a["b02"] u10^2 u01)/u01^2,
    (u01 (a["a20"] + a["b11"]) - u10 (a["a11"] + a["b02"]))/u01}];

addCheck["A4.1", "nilpotent 2-jet (y, m1 x^2 + n1 xy) from a general f with tr = det = 0 != Df",
  "(A.13)->(4.23), m1 n1 from (A.14) [N1trans->Nr2]"];
test["A4.1"] := Module[{vals, f, Phi, mn},
   vals = {"b01" -> -a10, "b10" -> -a10^2/a01};
   f = field[2, vals];
   Phi = {x - (a10 a02 + a01 (2 a11 + b02))/(4 a01^2) x^2 - a02/(2 a01) x y,
     a10 x + a01 y + (a01 a20 - a10 (2 a11 + b02))/(2 a01) x^2 - (a10 a02 + a01 b02)/(2 a01) x y};
   mn = m1n1[Function[nm, valOf[nm, vals]]];
   zeroQ[lawResidual[{y, mn[[1]] x^2 + mn[[2]] x y}, f, Phi, 1, 2]]];

addCheck["A4.2", "second form of m1 in (A.14): m1 = 1/2 a01 Q(eta, eta), with Q from (4.10)",
  "(A.14), (4.10) [Gq1]"];
test["A4.2"] := Module[{vals, a, P, vals0, a0},
   vals = {"b01" -> -a10, "b10" -> -a10^2/a01};
   a = Function[nm, valOf[nm, vals]];
   P = {a01, -a10, a10/a01, a20, a11, a02, b20, b11, b02};
   vals0 = {"a10" -> 0, "b01" -> 0, "b10" -> 0};
   a0 = Function[nm, valOf[nm, vals0]];
   eqQ[m1n1[a][[1]], 1/2 a01 qAtEta[P, a10/a01]] &&
    eqQ[qPaper[P, a10/a01, a10/a01], qAtEta[P, a10/a01]] &&              (* literal (4.10) form, a10 != 0 *)
    eqQ[m1n1[a0][[1]], 1/2 a01 qAtEta[{a01, 0, 0, a20, a11, a02, b20, b11, b02}, 0]]];   (* a10 = 0 *)

addCheck["A4.3", "a01 = 0 (Df = [[0,0],[b10,0]]): (A.13) after the exchange (A.1)", "(A.13)+(A.1) [N1trans, swap]"];
test["A4.3"] := Module[{f, sw, A, Phip, mn},
   f = field[2, {"a10" -> 0, "a01" -> 0, "b01" -> 0}];
   sw = {"a10" -> 0, "a01" -> b10, "b10" -> 0, "b01" -> 0,
     "a20" -> b02, "a11" -> b11, "a02" -> b20, "b20" -> a02, "b11" -> a11, "b02" -> a20};
   A = Function[nm, nm /. sw];
   Phip = {x - (A["a10"] A["a02"] + A["a01"] (2 A["a11"] + A["b02"]))/(4 A["a01"]^2) x^2 - A["a02"]/(2 A["a01"]) x y,
     A["a10"] x + A["a01"] y + (A["a01"] A["a20"] - A["a10"] (2 A["a11"] + A["b02"]))/(2 A["a01"]) x^2 -
      (A["a10"] A["a02"] + A["a01"] A["b02"])/(2 A["a01"]) x y};
   mn = m1n1[A];
   zeroQ[lawResidual[{y, mn[[1]] x^2 + mn[[2]] x y}, f, swap /@ Phip, 1, 2]]];

addCheck["A4.4", "m1, n1 are reproduced on the normal form", "(A.14) applied to (4.23)"];
test["A4.4"] := And @@ MapThread[eqQ, {m1n1[coefFn[{y, mm x^2 + nn x y}]], {mm, nn}}];


(* ::Section:: *)
(*A.5  Z 2-jets (umbilics)*)


(* (4.34): W = [[I, lam I], [rho I, I]] diag(V, V) (a, b) *)
vMat[lam_, rho_] := {{1, -2 rho, rho^2}, {lam, -1 - lam rho, rho}, {lam^2, -2 lam, 1}};
wOf[lam_, rho_, a_List, b_List] := Module[{va = vMat[lam, rho].a, vb = vMat[lam, rho].b},
   Together /@ Join[va + lam vb, rho va + vb]];

(* (A.17) *)
lamRho[a_List, b_List] := Module[{rh},
   rh = Together[(a[[1]] + b[[2]])/(a[[2]] + b[[3]])];
   {Together[-(a[[1]] - 2 a[[2]] rh + a[[3]] rh^2)/(b[[1]] - 2 b[[2]] rh + b[[3]] rh^2)], rh}];

(* invert (4.34): the quadratic coefficients (a, b) of the field with given lam, rho, W *)
coeffsFromW[lam_, rho_, w_List] := Module[{u, v, vi},
   u = (w[[1 ;; 3]] - lam w[[4 ;; 6]])/(1 - lam rho);
   v = (w[[4 ;; 6]] - rho w[[1 ;; 3]])/(1 - lam rho);
   vi = Inverse[vMat[lam, rho]];
   {Together /@ (vi.u), Together /@ (vi.v)}];

zField[a_List, b_List] := field[2, {"a10" -> 0, "a01" -> 0, "b10" -> 0, "b01" -> 0,
    "a20" -> a[[1]], "a11" -> a[[2]], "a02" -> a[[3]], "b20" -> b[[1]], "b11" -> b[[2]], "b02" -> b[[3]]}];
zPhi[lam_, rho_, c10_, d01_] := {(x + lam y) c10, (rho x + y) d01};     (* (A.15), linear part *)

addCheck["A5.1", "2-jet of Mf in terms of W_i, for arbitrary lam, rho, c10, d01, psi0",
  "(A.15)->(A.16) [Ztrans->ZWfull]; det DPhi(0), det V"];
test["A5.1"] := Module[{a = {a20, a11, a02}, b = {b20, b11, b02}, w, k, g, Phi},
   w = wOf[lam, rho, a, b]; k = psi0/(1 - lam rho)^2;
   g = {k (w[[1]]/(2 c10) x^2 - w[[2]]/d01 x y + c10 w[[3]]/(2 d01^2) y^2),
     k (d01 w[[4]]/(2 c10^2) x^2 - w[[5]]/c10 x y + w[[6]]/(2 d01) y^2)};
   Phi = zPhi[lam, rho, c10, d01];
   zeroQ[lawResidual[g, zField[a, b], Phi, psi0, 2]] &&
    eqQ[Det[linearPart[Phi]], c10 d01 (1 - lam rho)] && eqQ[Det[vMat[lam, rho]], (lam rho - 1)^3]];

addCheck["A5.2", "(A.17) solves W1 = W5 = 0 for a general f; W1 - W5 = h(rho)(1 - lam rho)",
  "(A.17) [Wdg], (4.35) [Wdgroots]"];
test["A5.2"] := Module[{a = {a20, a11, a02}, b = {b20, b11, b02}, w, lr},
   w = wOf[lam, rho, a, b];
   lr = lamRho[a, b];
   eqQ[w[[1]] - w[[5]], (a20 + b11 - (a11 + b02) rho) (1 - lam rho)] &&
    Module[{w2 = wOf[lr[[1]], lr[[2]], a, b]}, eqQ[w2[[1]], 0] && eqQ[w2[[5]], 0]]];

addCheck["A5.3", "generic umbilic (xy + y^2/2, L1 x^2/2 + L2 y^2/2), end to end",
  "(A.15),(A.17),(A.18)->(4.31), L1 L2 from (4.33) [Zcoeffs01->Z1generic, L1L2W]"];
test["A5.3"] := Module[{w = {0, w2, w3, w4, 0, w6}, ab, k, c10, d01, l1, l2, g},
   ab = coeffsFromW[lam, rho, w];
   k = psi0/(1 - lam rho)^2;
   {c10, d01} = {k w2^2/w3, -k w2};                                       (* (A.18) *)
   {l1, l2} = {-w4 w3^2/w2^3, -w6/w2};                                     (* (4.33) *)
   g = {x y + y^2/2, l1 x^2/2 + l2 y^2/2};
   And @@ MapThread[eqQ, {lamRho @@ ab, {lam, rho}}] &&
    And @@ MapThread[eqQ, {wOf[lam, rho, ab[[1]], ab[[2]]], w}] &&
    zeroQ[lawResidual[g, zField @@ ab, zPhi[lam, rho, c10, d01], psi0, 2]]];

addCheck["A5.4", "K1-hilltop (K1 xy, x^2/2 +- y^2/2) when W3 = 0 != W2, all sign cases",
  "(A.19)->(4.32), K1 from (A.20) [Zcoeffshill1->Z1hilltops, K1K2W]"];
test["A5.4"] := And @@ Flatten[Table[Module[{w4 = s4 p^2, w6 = s6 q^2, sw = s4 s6, w, ab, k, c10, d01, k1},
      w = {0, w2, 0, w4, 0, w6};                     (* |W4| = p^2, |W6| = q^2 *)
      ab = coeffsFromW[lam, rho, w];
      k = psi0/(1 - lam rho)^2;
      {c10, d01} = {k p q, k sw w6};                 (* (A.19) *)
      k1 = -w2/w6 sw;                                (* (A.20) *)
      zeroQ[lawResidual[{k1 x y, x^2/2 + sw y^2/2}, zField @@ ab, zPhi[lam, rho, c10, d01], psi0, 2]]],
     {s4, {1, -1}}, {s6, {1, -1}}]];

addCheck["A5.5", "K2-hilltop (K2 y^2/2, x^2/2 +- y^2/2) when W2 = 0 != W3, all sign cases",
  "(A.19)->(4.32), K2 from (A.20) [Zcoeffshill1->Z1hilltops, K1K2W]"];
test["A5.5"] := And @@ Flatten[Table[Module[{w4 = s4 p^2, w6 = s6 q^2, sw = s4 s6, w, ab, k, c10, d01, k2},
      w = {0, 0, w3, w4, 0, w6};
      ab = coeffsFromW[lam, rho, w];
      k = psi0/(1 - lam rho)^2;
      {c10, d01} = {k p q, k sw w6};
      k2 = w3 p/q^3;                                 (* (A.20): W3 |W4|^(1/2)/|W6|^(3/2) *)
      zeroQ[lawResidual[{k2 y^2/2, x^2/2 + sw y^2/2}, zField @@ ab, zPhi[lam, rho, c10, d01], psi0, 2]]],
     {s4, {1, -1}}, {s6, {1, -1}}]];

addCheck["A5.6", "lam rho = 1 exactly when the zero-divergence line is invariant under j^2 f",
  "Prop 4.10, Sec. 4.6, A.5 [thm:Z]: j^2[f.grad(div f)] on Xi vanishes iff lam rho = 1"];
test["A5.6"] := Module[{lr, rh, xx, yy, f1, f2, flow, aA, bB},
   lr = lamRho[{a20, a11, a02}, {b20, b11, b02}]; rh = lr[[2]];
   {xx, yy} = {t, -rh t};          (* div j^2 f = (a11 + b02)(rho x + y): Xi = {(t, -rho t)} *)
   f1 = a20 xx^2/2 + a11 xx yy + a02 yy^2/2; f2 = b20 xx^2/2 + b11 xx yy + b02 yy^2/2;
   flow = f1 (a20 + b11) + f2 (a11 + b02);
   aA = a20 - 2 a11 rh + a02 rh^2; bB = b20 - 2 b11 rh + b02 rh^2;
   eqQ[flow, 1/2 (a11 + b02) t^2 (rh aA + bB)] && eqQ[lr[[1]] rh - 1, -(rh aA + bB)/bB]];

addCheck["A5.7", "K3-hilltop (x^2/2 + K3 y^2/2, -xy + y^2/2) when lam rho = 1",
  "(A.21),(A.22)->(4.36), K3 from (A.23) [divlambda, Zcoeffsbad->Z1bad, K3W]"];
test["A5.7"] := Module[{vb11, vb20, aA, a, b, lr, lamp, w, k, c10, d01, k3},
   vb11 = rho (a11 + b02) - a20;                       (* h(rho) = 0 *)
   aA = a20 - 2 a11 rho + a02 rho^2;
   vb20 = -rho aA + 2 vb11 rho - b02 rho^2;            (* lam rho = 1 for lam from (A.17) *)
   a = {a20, a11, a02}; b = {vb20, vb11, b02};
   lr = lamRho[a, b];
   lamp = rho (a02 rho - a11)/(vb20 - vb11 rho);      (* (A.21) *)
   w = wOf[lamp, rho, a, b];
   k = psi0/(1 - lamp rho)^2;
   {c10, d01} = {k w[[1]], k w[[6]]};                  (* (A.22) *)
   k3 = w[[1]] w[[3]]/w[[6]]^2;                        (* (A.23) *)
   eqQ[lr[[2]], rho] && eqQ[lr[[1]] rho, 1] && eqQ[w[[2]], 0] && eqQ[w[[4]], 0] && eqQ[w[[1]], w[[5]]] &&
    zeroQ[lawResidual[{x^2/2 + k3 y^2/2, -x y + y^2/2}, zField[a, b], zPhi[lamp, rho, c10, d01], psi0, 2]]];

addCheck["A5.8", "divergence-free 2-jets: W1-W5 = W2-W6 = 0, L2 = -1, L1 = Y3^2/Y2^3, L1 - 4 = -det S Y1^2/Y2^3, disc Y2 = -det S, W3 ~ (1 - lam rho) Y3",
  "A.5, divergence-free paragraph; (4.30) [ZS]"];
test["A5.8"] := Module[{va11 = -b02, vb11 = -a20, a, b, wf, lm, w, dets, y1, y2, y3, del, c2, c1, c0, ok},
   a = {a20, va11, a02}; b = {b20, vb11, b02};
   wf = wOf[lam, rho, a, b];
   ok = eqQ[wf[[1]], wf[[5]]] && eqQ[wf[[2]], wf[[6]]];
   lm = -(a20 - 2 va11 rho + a02 rho^2)/(b20 - 2 vb11 rho + b02 rho^2);       (* (A.17), rho free *)
   w = wOf[lm, rho, a, b];
   dets = -(a20 b02 - a02 b20)^2 + 4 (a20 vb11 - va11 b20) (va11 b02 - a02 vb11);
   y1 = a02 rho^3 + 3 b02 rho^2 + 3 a20 rho + b20;
   y2 = a20^2 - b02 b20 - a02 b20 rho + b02^2 rho^2 + a20 rho (b02 - a02 rho);
   y3 = (a02^2 b20 - 3 a02 a20 b02 + 2 b02^3) rho^3 + (3 a02 b02 b20 - 6 a02 a20^2 + 3 a20 b02^2) rho^2 +
     (6 b02^2 b20 - 3 a02 a20 b20 - 3 a20^2 b02) rho + (3 a20 b02 b20 - a02 b20^2 - 2 a20^3);
   del = b20 - 2 vb11 rho + b02 rho^2;
   ok = ok && eqQ[w[[4]], y1] && eqQ[w[[2]], -y1 y2/del^2] && eqQ[w[[3]], -y1 y3/del^3] && eqQ[w[[6]], w[[2]]];
   ok = ok && eqQ[1 - lm rho, y1/del] && eqQ[-w[[6]]/w[[2]], -1];
   ok = ok && eqQ[-w[[4]] w[[3]]^2/w[[2]]^3, y3^2/y2^3];                       (* L1 from (4.33) *)
   ok = ok && eqQ[y3^2 - 4 y2^3, -dets y1^2];                                  (* L1 - 4 = -det S Y1^2/Y2^3 *)
   {c2, c1, c0} = {b02^2 - a20 a02, a20 b02 - a02 b20, a20^2 - b02 b20};
   ok && eqQ[y2, c2 rho^2 + c1 rho + c0] && eqQ[c1^2 - 4 c2 c0, -dets]];

addCheck["A5.9", "det S: value -L1(K2^2 L1 + 4 K1^2 L2) on (4.29); transforms by psi0^4/(det A)^2 under any linear M (so its sign is invariant)",
  "(4.30) [ZS], (4.29) [Z1]"];
detSof[c_] := -(c["a20"] c["b02"] - c["a02"] c["b20"])^2 + 4 (c["a20"] c["b11"] - c["a11"] c["b20"]) (c["a11"] c["b02"] - c["a02"] c["b11"]);
test["A5.9"] := Module[{f, mf},
   f = field[2, {"a10" -> 0, "a01" -> 0, "b10" -> 0, "b01" -> 0}];
   mf = applyM[f, {pp x + qq y, rr x + ss y}, psi0, 2];
   eqQ[detSof[coefFn[{k1 x y + k2 y^2/2, l1 x^2/2 + l2 y^2/2}]], -l1 (k2^2 l1 + 4 k1^2 l2)] &&
    eqQ[detSof[coefFn[mf]], psi0^4/(pp ss - qq rr)^2 detSof[coefFn[f]]]];

addCheck["A5.10", "coupled saddle-node example of Sec. 8: Phi from (A.24) and L1, L2",
  "(A.24) and the L1, L2 that follow it"];
test["A5.10"] := Module[{a = {2, 0, 2 e1}, b = {2, 0, 2 e2}, lr, w, k, c10, d01, Phi, pre, PhiPaper},
   lr = lamRho[a, b]; w = wOf[lr[[1]], lr[[2]], a, b];
   k = 1/(1 - lr[[1]] lr[[2]])^2;                                     (* psi0 = 1 *)
   {c10, d01} = {k w[[2]]^2/w[[3]], -k w[[2]]};
   Phi = zPhi[lr[[1]], lr[[2]], c10, d01];
   pre = 2 e2 (e2 - e1)/(e1 + 2 e2^2 + e2^3);
   PhiPaper = {pre ((1 + e2) e2 x - (e2^2 + e1) y) e2/(e1 - e2^3), pre (x + e2 y)};
   zeroQ[Phi - PhiPaper] &&
    eqQ[-w[[4]] w[[3]]^2/w[[2]]^3, (e1 - e2^3)^2/(e2^3 (e2 - e1))] &&
    eqQ[-w[[6]]/w[[2]], (1 + e2) (e1 + e2^2)/(e2 (e2 - e1))]];

addCheck["A5.11", "L1, L2, K1, K2, K3 are reproduced on their own normal forms (K3 with lam' = 0, as noted after (A.21))",
  "(4.33), (A.20), (A.23) applied to (4.31), (4.32), (4.36)"];
wAt[F_List] := Module[{c = coefFn[F], a, b}, a = c /@ {"a20", "a11", "a02"}; b = c /@ {"b20", "b11", "b02"};
   wOf[Sequence @@ lamRho[a, b], a, b]];
wAt[F_List, lam0_, rho0_] := Module[{c = coefFn[F]}, wOf[lam0, rho0, c /@ {"a20", "a11", "a02"}, c /@ {"b20", "b11", "b02"}]];
test["A5.11"] := Module[{w, ok},
   w = wAt[{x y + y^2/2, l1 x^2/2 + l2 y^2/2}];
   ok = eqQ[w[[1]], 0] && eqQ[w[[5]], 0] && eqQ[-w[[4]] w[[3]]^2/w[[2]]^3, l1] && eqQ[-w[[6]]/w[[2]], l2];
   Do[
    w = wAt[{kk x y, x^2/2 + sg y^2/2}];                                   (* K1-hilltop, sigma_w = sg *)
    ok = ok && eqQ[w[[3]], 0] && eqQ[-w[[2]]/w[[6]] sg, kk];
    w = wAt[{kk y^2/2, x^2/2 + sg y^2/2}];                                 (* K2-hilltop, |W4| = |W6| = 1 *)
    ok = ok && eqQ[w[[2]], 0] && eqQ[w[[4]], 1] && eqQ[w[[6]], sg] && eqQ[w[[3]], kk],
    {sg, {1, -1}}];
   w = wAt[{x^2/2 + kk y^2/2, -x y + y^2/2}, 0, 0];                         (* K3-hilltop with lam' = rho = 0 *)
   ok && eqQ[w[[2]], 0] && eqQ[w[[4]], 0] && eqQ[w[[1]], w[[5]]] && eqQ[w[[1]] w[[3]]/w[[6]]^2, kk]];

addCheck["A6.1", "the exchange (A.1) is valid in general: if (Phi', psi') normalises f' = S f(S u), then (Phi' o S, psi' o S) normalises f",
  "(A.1) [swap]"];
test["A6.1"] := Module[{f, phip, g, psip, fsw, rp, r0},
   f = field[2, {}]; phip = field[2, {}, "c", "d"]; g = field[2, {}, "g", "h"];
   psip = p00 + p10 x + p01 y;
   fsw = {swap[f[[2]]], swap[f[[1]]]};                   (* f'(u) = S f(S u) *)
   rp = lawResidual[g, fsw, phip, psip, 2];
   r0 = lawResidual[g, f, swap /@ phip, swap[psip], 2];
   zeroQ[r0 - (swap /@ rp)]];


(* ::Section:: *)
(*M  How the invariants transform under an arbitrary M*)


(* ::Text:: *)
(*The A-checks show that each formula returns its coefficient when applied to its own normal form. The M-checks apply a completely general M = (Phi, psi) to each normal form, with DPhi(0,0) = {{p, q}, {r, s}}, psi(0,0) = psi0 > 0 and all higher-order coefficients of Phi and psi symbolic, and compute the exact factor by which each quantity is multiplied. Higher-order terms of Phi and psi drop out in every case. A quantity's sign is invariant under all M exactly when its factor is positive.*)


(* general M: linear part {{pp, qq}, {rr, ss}}, psi(0) = psi0, all higher coefficients symbolic *)
generalM[orderPhi_, orderPsi_] := Module[{phi, ps},
   phi = {pp x + qq y, rr x + ss y};
   Do[phi += {sym["c" <> ToString[i] <> ToString[n - i]], sym["d" <> ToString[i] <> ToString[n - i]]} x^i y^(n - i),
    {n, 2, orderPhi}, {i, n, 0, -1}];
   ps = psi0;
   Do[ps += sym["e" <> ToString[i] <> ToString[n - i]] x^i y^(n - i), {n, 1, orderPsi}, {i, n, 0, -1}];
   {phi, ps}];

addCheck["M1", "G0: under any M, T -> psi0 T and D -> psi0^2 D, so delta = D/T^2 and sign T are invariant",
  "(4.1) [trans] with general M; (4.7) [G0jet]"];
test["M1"] := Module[{gm = generalM[2, 1], f = field[1, {}], c, cm, tr0, dt0, trm, dtm},
   c = coefFn[f]; cm = coefFn[applyM[f, gm[[1]], gm[[2]], 1]];
   tr0 = c["a10"] + c["b01"]; dt0 = c["a10"] c["b01"] - c["a01"] c["b10"];
   trm = cm["a10"] + cm["b01"]; dtm = cm["a10"] cm["b01"] - cm["a01"] cm["b10"];
   eqQ[trm, psi0 tr0] && eqQ[dtm, psi0^2 dt0] && eqQ[dtm/trm^2, dt0/tr0^2]];

addCheck["M2", "fold: under any M, q1 -> psi0^5 p (p +- q)^2/(det DPhi(0))^2 q1, so the sign of q1 is NOT invariant",
  "(4.10) [Gq1] with general M; e.g. Phi = -id maps (y + q x^2, +-y) to (y - q x^2, +-y)"];
test["M2"] := Module[{gm = generalM[2, 1]},
   And @@ Table[Module[{c = coefFn[applyM[{y + qf x^2, sg y}, gm[[1]], gm[[2]], 2]]},
       eqQ[q1Formula[{c["a01"], c["b01"], c["a10"]/c["a01"], c["a20"], c["a11"], c["a02"], c["b20"], c["b11"], c["b02"]}],
        psi0^5 pp (pp + sg qq)^2/(pp ss - qq rr)^2 qf]], {sg, {1, -1}}] &&
    And @@ Table[zeroQ[lawResidual[{y - qf x^2, sg y}, {y + qf x^2, sg y}, {-x, -y}, 1, 2]], {sg, {1, -1}}]];

addCheck["M3", "G_r and O_r: the residual scaling Phi = k id gives q_r -> q_r/k^r and l_r -> l_r/k^(2r), so sign q_r is invariant only for even r, and sign l_r always",
  "(4.9) [G1], (4.14) [O3] and their higher-r forms"];
test["M3"] := And @@ Flatten[{
     Table[zeroQ[lawResidual[{y + qf/kk^r x^(r + 1), sg y}, {y + qf x^(r + 1), sg y}, {kk x, kk y}, 1, r + 1]],
      {r, 1, 4}, {sg, {1, -1}}],
     Table[zeroQ[lawResidual[{y + ll/kk^(2 r) x^(2 r + 1), -x}, {y + ll x^(2 r + 1), -x}, {kk x, kk y}, 1, 2 r + 1]],
      {r, 1, 2}]}];

addCheck["M4", "nilpotent: under any M, m1 -> psi0^2 m1/p and n1 -> psi0 n1/p, so only sign(m1 n1) is invariant",
  "(A.14) with general M; (4.23) [Nr2]"];
test["M4"] := Module[{gm = generalM[2, 1], mn},
   mn = m1n1[coefFn[applyM[{y, mm x^2 + nn x y}, gm[[1]], gm[[2]], 2]]];
   eqQ[mn[[1]], psi0^2/pp mm] && eqQ[mn[[2]], psi0/pp nn] && eqQ[mn[[1]] mn[[2]], psi0^3/pp^2 mm nn]];

addCheck["M5", "Hopf: under any M (cubic Phi, quadratic psi), l1 -> l1/(p^2 + q^2), so the sign of l1 is invariant",
  "(4.20) [lyapab] with general M; (4.14) [O3]", "", True];
test["M5"] := Module[{gm = generalM[3, 2], c},
   c = coefFn[applyM[{y + ll x^3, -x}, gm[[1]], gm[[2]], 3]];
   eqQ[c["a10"] + c["b01"], 0] && eqQ[c["a10"] c["b01"] - c["a01"] c["b10"], psi0^2] &&    (* sqrt(delta) = psi0 *)
    eqQ[lyapunovL1[c, psi0^2, psi0], ll/(pp^2 + qq^2)]];

addCheck["M6", "umbilic: under any M, L1 and L2 are unchanged (true moduli)",
  "(4.33) [L1L2W] with general M; (4.31) [Z1generic]"];
test["M6"] := Module[{gm = generalM[2, 1], c, a, b, w},
   c = coefFn[applyM[{x y + y^2/2, l1 x^2/2 + l2 y^2/2}, gm[[1]], gm[[2]], 2]];
   a = c /@ {"a20", "a11", "a02"}; b = c /@ {"b20", "b11", "b02"};
   w = wOf[Sequence @@ lamRho[a, b], a, b];
   eqQ[-w[[4]] w[[3]]^2/w[[2]]^3, l1] && eqQ[-w[[6]]/w[[2]], l2]];

addCheck["M7", "hilltops: under any M, K1 and K3 are unchanged and K2 -> sign(s det DPhi(0)) K2, so only |K2| is invariant; e.g. Phi = (-x, y) maps K2 -> -K2",
  "(A.20) [K1K2W], (A.21) [divlambda], (A.23) [K3W] with general M; (4.32) [Z1hilltops], (4.36) [Z1bad]"];

(* lam, rho and W1..W6 of (4.34) for M F, with lam from (A.17), or lam' from (A.21) when lamPrime is True *)
wAfterM[F_List, gm_List, lamPrime_: False] := Module[{c, a, b, lr},
   c = coefFn[applyM[F, gm[[1]], gm[[2]], 2]];
   a = c /@ {"a20", "a11", "a02"}; b = c /@ {"b20", "b11", "b02"};
   lr = lamRho[a, b];
   If[lamPrime, lr[[1]] = lr[[2]] (a[[3]] lr[[2]] - a[[2]])/(b[[1]] - b[[2]] lr[[2]])];
   {lr[[1]], lr[[2]], wOf[lr[[1]], lr[[2]], a, b]}];

test["M7"] := Module[{gm = generalM[2, 1], dd = pp ss - qq rr, w, f3, lr, ok = True},     (* dd = det DPhi(0,0) *)
   Do[
    (* K1-hilltop (K xy, x^2/2 +- y^2/2). M f is again a K1-hilltop (W1 = W3 = W5 = 0), and
       W4 W6 = sg (psi0 D/(p^2 s))^2, so sigma_w = sign(W4 W6) = sg is unchanged. Then (A.20) gives
       K1 = -(W2/W6) sigma_w = K: the value of K1 is invariant. *)
    w = wAfterM[{kk x y, x^2/2 + sg y^2/2}, gm][[3]];
    ok = ok && eqQ[w[[1]], 0] && eqQ[w[[3]], 0] && eqQ[w[[5]], 0] &&
      eqQ[w[[4]] w[[6]], sg (psi0 dd/(pp^2 ss))^2] && eqQ[-w[[2]]/w[[6]] sg, kk];
    (* K2-hilltop (K y^2/2, x^2/2 +- y^2/2). M f is again a K2-hilltop (W1 = W2 = W5 = 0), with
           W3 = K psi0 D/s^3,   W4 = psi0 D/p^3,   W6 = sg psi0 D/(p s^2),
       so sigma_w = sg is unchanged and |W4|^(1/2)/|W6|^(3/2) = |s|^3/(psi0 |D|). Then (A.20) gives
       K2 = W3 |W4|^(1/2)/|W6|^(3/2) = K D |s|^3/(|D| s^3) = sign(s D) K. The absolute values
       become a table over sD = sign(s D), with |s|^3/|D| = sD s^3/D. *)
    w = wAfterM[{kk y^2/2, x^2/2 + sg y^2/2}, gm][[3]];
    ok = ok && eqQ[w[[1]], 0] && eqQ[w[[2]], 0] && eqQ[w[[5]], 0] &&
      eqQ[w[[3]], kk psi0 dd/ss^3] && eqQ[w[[4]], psi0 dd/pp^3] && eqQ[w[[6]], sg psi0 dd/(pp ss^2)] &&
      And @@ Table[eqQ[w[[3]] sD ss^3/(psi0 dd), sD kk], {sD, {1, -1}}],
    {sg, {1, -1}}];
   (* K3-hilltop (x^2/2 + K y^2/2, -xy + y^2/2). M f again has lam rho = 1 by (A.17); (A.21) gives
      lam' = -q/s (no longer 0/0, as it is on the normal form itself, cf. A5.11), with W2 = W4 = 0 and
      W1 = W5, and (A.23) gives K3 = W1 W3/W6^2 = K: the value of K3 is invariant. *)
   f3 = {x^2/2 + kk y^2/2, -x y + y^2/2};
   lr = wAfterM[f3, gm];
   ok = ok && eqQ[lr[[1]] lr[[2]], 1];
   lr = wAfterM[f3, gm, True]; w = lr[[3]];
   ok = ok && eqQ[lr[[1]], -qq/ss] && eqQ[lr[[2]], -rr/pp] && eqQ[w[[2]], 0] && eqQ[w[[4]], 0] &&
     eqQ[w[[1]], w[[5]]] && eqQ[w[[1]] w[[3]]/w[[6]]^2, kk];
   (* The explicit example: the reflection Phi = (-x, y) (p = -1, s = 1, D = -1) fixes K1 and flips K2. *)
   ok && And @@ Flatten[Table[{
       zeroQ[lawResidual[{kk x y, x^2/2 + sg y^2/2}, {kk x y, x^2/2 + sg y^2/2}, {-x, y}, 1, 2]],
       zeroQ[lawResidual[{-kk y^2/2, x^2/2 + sg y^2/2}, {kk y^2/2, x^2/2 + sg y^2/2}, {-x, y}, 1, 2]]},
      {sg, {1, -1}}]]];


(* ::Section:: *)
(*Runner*)


prefixQ[id_String, k_String] := StringLength[k] <= StringLength[id] && ToLowerCase[StringTake[id, StringLength[k]]] === ToLowerCase[k];
pad[s_String, n_Integer] := s <> StringJoin[Table[" ", {Max[0, n - StringLength[s]]}]];

(* under a FAIL: each comparison that failed, as written in the check, and what did not cancel *)
printDiagnostics[limit_: 3] := Module[{indent = pad["", 23]},
   If[diag === {}, Print[indent, "(no comparison was recorded: the check returned False without using eqQ/zeroQ)"]];
   Do[Print[indent, "failed at  ", d[[1]], If[d[[2]] =!= "", "   (" <> d[[2]] <> ")", ""]];
    Do[Print[indent, "  ", ln], {ln, d[[3]]}],
    {d, Take[diag, Min[limit, Length[diag]]]}];
   If[Length[diag] > limit, Print[indent, "... and ", Length[diag] - limit, " more failed comparisons"]]];

RunGeoCatVerify[filter_String: "", quick_: False] := Module[{todo, results = {}, notes = {}, t0 = AbsoluteTime[], tm, ok, status, n},
   todo = Select[checks, (filter === "" || prefixQ[#[[1]], filter] || StringContainsQ[#[[2]], filter]) && !(TrueQ[quick] && #[[5]]) &];
   Print["Verification of Appendix A of \"A catastrophe theory of vector fields\" (Jeffrey & Pereira)"];
   Print["Each check is exact symbolic algebra on a general field written as in (4.2).\n"];
   Do[
    diag = {};
    {tm, ok} = AbsoluteTiming[TrueQ[test[c[[1]]]]];
    status = If[ok, "PASS", "FAIL"];
    AppendTo[results, {c[[1]], status}];
    Print[pad[c[[1]], 8], pad[status, 6], pad[ToString[NumberForm[tm, {5, 2}]] <> "s", 9], c[[2]], If[c[[4]] =!= "", " *", ""]];
    Print[pad["", 23], c[[3]]];
    If[!ok, printDiagnostics[]];
    If[c[[4]] =!= "", AppendTo[notes, {c[[1]], c[[4]]}]],
    {c, todo}];
   n = Count[results, {_, "PASS"}];
   Print["\n", n, " passed, ", Length[results] - n, " failed (", ToString[NumberForm[AbsoluteTime[] - t0, {5, 1}]], " s)"];
   If[notes =!= {}, Print["\nNotes (*):"]; Do[Print["  ", pad[nt[[1]], 7], nt[[2]]], {nt, notes}]];
   results];

End[];
EndPackage[];


(* ::Section:: *)
(*Run*)


GeoCatVerify`RunGeoCatVerify[];
