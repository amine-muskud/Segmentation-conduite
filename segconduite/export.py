from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .entrainement import normaliser


def exporter_onnx(modele, chemin, hauteur, largeur):
    modele = modele.eval().to(memory_format=torch.contiguous_format)
    exemple = torch.zeros(1, 3, hauteur, largeur)
    torch.onnx.export(
        modele,
        (exemple,),
        str(chemin),
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "lot"}, "logits": {0: "lot"}},
        opset_version=17,
        dynamo=False,
    )


def onnx_int8(source, cible, calibration, lot=8, methode="percentile", par_canal=True):
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    lots = [
        np.ascontiguousarray(normaliser(calibration[i : i + lot]).contiguous().numpy())
        for i in range(0, len(calibration), lot)
    ]

    class Lecteur(CalibrationDataReader):
        def __init__(self):
            self.lots = iter({"image": x} for x in lots)

        def get_next(self):
            return next(self.lots, None)

    calibre, options = {
        "minmax": (CalibrationMethod.MinMax, {}),
        "entropie": (CalibrationMethod.Entropy, {}),
        "percentile": (CalibrationMethod.Percentile, {"CalibPercentile": 99.99}),
        "percentile_99.999": (CalibrationMethod.Percentile, {"CalibPercentile": 99.999}),
    }[methode]
    prepare = Path(cible).with_suffix(".pre.onnx")
    quant_pre_process(str(source), str(prepare))
    quantize_static(
        str(prepare),
        str(cible),
        Lecteur(),
        quant_format=QuantFormat.QDQ,
        per_channel=par_canal,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=calibre,
        extra_options=options,
    )
    prepare.unlink()


def session(chemin, fils=4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = fils
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(chemin), options, providers=["CPUExecutionProvider"])


class ModeleOnnx(nn.Module):
    def __init__(self, chemin, fils=4):
        super().__init__()
        self.session = session(chemin, fils)

    def forward(self, x):
        entree = np.ascontiguousarray(x.contiguous().numpy(), dtype=np.float32)
        return torch.from_numpy(self.session.run(None, {"image": entree})[0])


def latence_ms(fonction, repetitions=50, echauffement=10):
    for _ in range(echauffement):
        fonction()
    mesures = []
    for _ in range(repetitions):
        debut = time.perf_counter()
        fonction()
        mesures.append(time.perf_counter() - debut)
    return float(np.median(mesures) * 1000)


def latence_torch(modele, hauteur, largeur, fils):
    torch.set_num_threads(fils)
    modele = modele.eval().to(memory_format=torch.channels_last)
    x = torch.randn(1, 3, hauteur, largeur).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        return latence_ms(lambda: modele(x))


def latence_onnx(chemin, hauteur, largeur, fils):
    s = session(chemin, fils)
    x = np.random.default_rng(0).standard_normal((1, 3, hauteur, largeur)).astype(np.float32)
    return latence_ms(lambda: s.run(None, {"image": x}))


def taille_mo(chemin):
    return Path(chemin).stat().st_size / 1e6
