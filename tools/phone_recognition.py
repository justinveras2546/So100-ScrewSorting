"""Reconnaissance DINOv2 des objets photographiés au téléphone et contrôle de la règle d'acceptation.

Données : data/phone_objects/reference_manifest.json, des photos de référence avec chacune un
rectangle tracé par l'opérateur, et une scène de test commune avec des rectangles de requête.
Les rectangles indiquent où est l'objet (pas de détecteur) ; les recadrages gardent leur fond.
Ni position stéréo, ni commande du bras.

Sorties (dans --out) :
  dinov2_one_reference.jpg        scène annotée avec une photo de référence par objet
  dinov2_multiple_references.jpg  scène annotée avec toutes les photos de référence
  ref_XX_<objet>.jpg               recadrages de référence utilisés
  results.json                    résultats de la scène + contrôle de la règle

Contrôle de la règle, indépendant des rectangles de la scène :
  known    chaque référence contre les autres (leave-one-out) : doit être acceptée
  unknown  chaque référence / requête contre les références sans son propre objet : doit être rejetée
Règle par défaut (score >= 0,45, écart >= 0,35) choisie ainsi le 2026-12-02 : objets connus
0,69-0,90 (écart >= 0,59), inconnus simulés <= 0,18 (écart <= 0,17). Relancer après avoir ajouté
des objets, et ajouter de vraies photos de distracteurs avant de s'y fier.

Demande les dépendances `recognition` et facebook/dinov2-small en cache local
(tools/download_object_encoder.py).

  python tools/phone_recognition.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lib import files, objects  # noqa: E402
from lib.objects import image  # noqa: E402


def get_crop(im, rect):
    x, y, w, h = rect
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > im.shape[1] or y + h > im.shape[0]:
        raise ValueError(f"Rectangle {rect} invalide pour {im.shape}")
    return im[y:y + h, x:x + w].copy()


def rank(query, refs, similarity):
    """Meilleur score par objet, du plus haut au plus bas : [(objet, score, fichier de référence), ...]."""
    best = {}
    for name, filename, desc in refs:
        s = similarity(query, desc)
        if name not in best or s > best[name][0]:
            best[name] = (s, filename)
    return sorted(((n, s, f) for n, (s, f) in best.items()), key=lambda r: r[1], reverse=True)


def decide(ranked, threshold, margin):
    name, score, _ = ranked[0]
    gap = score - ranked[1][1] if len(ranked) > 1 else None
    accepted = score >= threshold and (gap is None or gap >= margin)
    return name, score, gap, accepted


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/phone_objects")
    ap.add_argument("--out", default="outputs/phone_recognition")
    ap.add_argument("--model", default=None, help="modèle DINOv2 du cache local (défaut : objects.model)")
    ap.add_argument("--threshold", type=float, default=None, help="score min (défaut : objects.threshold)")
    ap.add_argument("--margin", type=float, default=None,
                    help="écart min avec le deuxième objet (défaut : objects.margin)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    ocfg = files.load_config(args.config).get("objects") or {}
    args.model = args.model or ocfg.get("model", "facebook/dinov2-small")
    args.threshold = args.threshold if args.threshold is not None else ocfg.get("threshold", objects.THRESHOLD)
    args.margin = args.margin if args.margin is not None else ocfg.get("margin", objects.MARGIN)
    data, out = files.resolve(args.data), files.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((data / "reference_manifest.json").read_text())
    if any(r["file"] == manifest["test_scene"] for r in manifest["references"]):
        raise ValueError("La scène de test ne doit pas servir de référence")

    encoder = objects.load_encoder(args.model)

    def describe(cut):
        return encoder["describe"](cut, np.ones(cut.shape[:2], bool))
    similarity = objects.similarity

    refs = []  # (objet, fichier, vecteur, original)
    for i, r in enumerate(manifest["references"]):
        cut = get_crop(image(data / r["file"]), r["rect"])
        cv2.imwrite(str(out / f"ref_{i:02d}_{r['object']}.jpg"), cut)
        refs.append((r["object"], r["file"], describe(cut), r["original"]))
        print(f"Référence {i + 1}/{len(manifest['references'])} encodée", flush=True)
    scene = image(data / manifest["test_scene"])
    queries = [(q["expected"], q["rect"], describe(get_crop(scene, q["rect"]))) for q in manifest["queries"]]

    # 1. scène annotée, avec une référence par objet puis avec toutes les références
    scene_results = {}
    for mode in ("one_reference", "multiple_references"):
        eligible = [(n, f, d) for n, f, d, original in refs if mode == "multiple_references" or original]
        overlay, rows = scene.copy(), []
        for expected, rect, desc in queries:
            ranked = rank(desc, eligible, similarity)
            best, score, gap, accepted = decide(ranked, args.threshold, args.margin)
            rows.append({"expected": expected, "best_candidate": best, "score": score, "margin": gap,
                         "accepted_identity": best if accepted else None,
                         "per_object": {n: {"score": s, "reference": f} for n, s, f in ranked}})
            x, y, w, h = rect
            colour = (0, 190, 0) if accepted and best == expected else (0, 140, 255)
            label = f"{best if accepted else 'INCONNU'} | meilleur {best}: {score:.3f}"
            cv2.rectangle(overlay, (x, y), (x + w, y + h), colour, 3)
            cv2.putText(overlay, label, (x, max(25, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4)
            cv2.putText(overlay, label, (x, max(25, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, .65, colour, 2)
        scene_results[mode] = rows
        cv2.imwrite(str(out / f"dinov2_{mode}.jpg"), overlay)

    # 2. contrôle de la règle : objets connus (leave-one-out) et inconnus simulés
    items = [(n, f, d, "known") for n, f, d, _ in refs] + [(e, "scene", d, "scene") for e, _, d in queries]
    check = {"known": [], "scene": [], "unknown": []}
    for i, (name, filename, desc, kind) in enumerate(items):
        others = [(n, f, d) for j, (n, f, d, _) in enumerate(refs) if j != i]
        best, score, gap, accepted = decide(rank(desc, others, similarity), args.threshold, args.margin)
        check[kind].append({"expected": name, "file": filename, "best_candidate": best, "score": score,
                            "margin": gap, "accepted": accepted, "correct": accepted and best == name})
        best, score, gap, accepted = decide(rank(desc, [r for r in others if r[0] != name], similarity),
                                            args.threshold, args.margin)
        check["unknown"].append({"hidden_object": name, "file": filename, "best_candidate": best,
                                 "score": score, "margin": gap, "wrongly_accepted": accepted})
    summary = {k: {"n": len(v), "accepted_correct": sum(r["correct"] for r in v),
                   "accepted_wrong": sum(r["accepted"] and not r["correct"] for r in v),
                   "min_score": min(r["score"] for r in v), "min_margin": min(r["margin"] for r in v)}
               for k, v in check.items() if k != "unknown"}
    summary["unknown"] = {"n": len(check["unknown"]),
                          "wrongly_accepted": sum(r["wrongly_accepted"] for r in check["unknown"]),
                          "max_score": max(r["score"] for r in check["unknown"]),
                          "max_margin": max(r["margin"] for r in check["unknown"])}

    payload = {"encoder": encoder["identity"], "model_commit": getattr(encoder["model"].config, "_commit_hash", None),
               "threshold": args.threshold, "margin": args.margin,
               "operator_selected_rectangles": True, "background_retained": True,
               "scene": scene_results, "acceptance_check": {"summary": summary, "cases": check}}
    (out / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
    for mode, rows in scene_results.items():
        for r in rows:
            print(f"{mode:20s} {r['expected']:10s} -> {r['accepted_identity'] or 'INCONNU':10s} "
                  f"score {r['score']:.3f} écart {r['margin']:.3f}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
