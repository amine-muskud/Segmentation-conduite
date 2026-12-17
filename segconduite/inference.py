from __future__ import annotations

import time

import numpy as np

from . import voies
from .donnees import reduire_image

MOYENNE = np.array([0.485, 0.456, 0.406], dtype=np.float32)
ECART = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pretraiter(image, taille):
    petite = reduire_image(np.asarray(image), taille).astype(np.float32) / 255
    return np.ascontiguousarray(((petite - MOYENNE) / ECART).transpose(2, 0, 1)[None])


class Segmenteur:
    def __init__(self, chemin, fils=4):
        from .export import session

        self.session = session(chemin, fils)
        forme = self.session.get_inputs()[0].shape
        self.taille = (int(forme[2]), int(forme[3]))

    def __call__(self, image):
        t0 = time.perf_counter()
        x = pretraiter(image, self.taille)
        t1 = time.perf_counter()
        logits = self.session.run(None, {"image": x})[0][0]
        classes = logits.argmax(0).astype(np.uint8)
        t2 = time.perf_counter()
        voie = voies.ajuster(classes)
        t3 = time.perf_counter()
        return {
            "classes": classes,
            "logits": logits,
            "voie": voie,
            "durees_ms": {
                "redimensionnement": 1000 * (t1 - t0),
                "reseau": 1000 * (t2 - t1),
                "voies": 1000 * (t3 - t2),
                "total": 1000 * (t3 - t0),
            },
        }
