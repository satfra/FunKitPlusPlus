(* Reads every .wl file in the directory $WL_EXPORT_DIR, held, as cpplib's WL export writes them, and checks:
   - each file is one association with the keys Equation, ExternalIndices, Indices, Diagrams, Contractions, whose
     Indices give a type to each external label;
   - each diagram has the keys Skeleton, LoopMomenta, Indices, Coefficient, Factors, a rational coefficient and one
     factor per object of the skeleton;
   - in each diagram, every line label of the skeleton occurs in exactly two factors, every external label in
     exactly one, and every other label made by cpplib (with a $ in its name) in one only; its Indices give a
     type to exactly these labels.
   Prints "Read <n> files", or "FAILED: <reason>" and exits with 1.
   Run: WL_EXPORT_DIR=<dir> wolfram -script read_wl_export.wl *)

fail[message_] := (Print["FAILED: ", message]; Exit[1]);

dir = Environment["WL_EXPORT_DIR"];
If[!StringQ[dir], fail["WL_EXPORT_DIR is not set"]];
files = FileNames["*.wl", dir];
If[files === {}, fail["there are no .wl files in " <> dir]];

(* The number of factors the symbol occurs in *)
occurrences[factors_, symbol_] := Count[factors, factor_ /; !FreeQ[factor, symbol]];

checkDiagram[where_, diagram_, externals_] := Module[{objects, labels, lines, made, factors},
  If[!AssociationQ[diagram] || Keys[diagram] =!= {"Skeleton", "LoopMomenta", "Indices", "Coefficient", "Factors"},
    fail[where <> ": a diagram has other keys than Skeleton, LoopMomenta, Indices, Coefficient, Factors"]];
  If[Head[diagram["Skeleton"]] =!= FTerm, fail[where <> ": a skeleton is no FTerm"]];
  If[!MatchQ[diagram["Coefficient"], _Integer | _Rational], fail[where <> ": a coefficient is not rational"]];
  objects = Rest[List @@ diagram["Skeleton"]];
  factors = diagram["Factors"];
  If[Length[factors] =!= Length[objects], fail[where <> ": a diagram has not one factor per object"]];

  (* Each leg is {momentum, {index labels}} *)
  labels = Union@Flatten[Flatten[objects[[All, 2]], 1][[All, 2]]];
  lines = Complement[labels, externals];
  Scan[If[occurrences[factors, #] =!= 2, fail[where <> ": the line label " <> ToString[#] <>
    " is not in exactly two factors"]] &, lines];
  Scan[If[occurrences[factors, #] =!= 1, fail[where <> ": the external label " <> ToString[#] <>
    " is not in exactly one factor"]] &, externals];
  made = Complement[Union@Cases[factors, s_Symbol /; StringContainsQ[SymbolName[s], "$"], Infinity], lines];
  Scan[If[occurrences[factors, #] =!= 1, fail[where <> ": the dummy " <> ToString[#] <>
    " is in several factors"]] &, made];
  If[Sort[Keys[diagram["Indices"]]] =!= Sort[SymbolName /@ Union[labels, made]] ||
      !AllTrue[Values[diagram["Indices"]], StringQ],
    fail[where <> ": the Indices of a diagram are not a type for each of its labels"]];
];

checkFile[file_] := Module[{held, equation, externals},
  held = Quiet@Import[file, "HeldExpressions"];
  If[!ListQ[held] || Length[held] =!= 1, fail[file <> " is not one expression"]];
  equation = ReleaseHold[First[held]];
  If[!AssociationQ[equation] || Keys[equation] =!= {"Equation", "ExternalIndices", "Indices", "Diagrams", "Contractions"},
    fail[file <> " is no association with the keys Equation, ExternalIndices, Indices, Diagrams, Contractions"]];
  externals = Union@Flatten[equation["ExternalIndices"][[All, 2, 2]]];
  If[!SubsetQ[Keys[equation["Indices"]], SymbolName /@ externals],
    fail[file <> ": the Indices of the equation miss an external label"]];
  Scan[checkDiagram[file, #, externals] &, equation["Diagrams"]];
];

Scan[checkFile, files];
Print["Read ", Length[files], " files"];
Exit[0];
