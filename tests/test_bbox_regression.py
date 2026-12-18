"""Regressao da bbox: YuNet devolve [x, y, w, h], o contrato e XYXY.

O extrator converte para [x1, y1, x2, y2] em FaceDetection.bbox
(src/embedders/auraface.py) e _draw_boxes desenha exatamente essas bordas.
"""

import numpy as np

from src.models import FaceDetection
from src.visualization import _draw_boxes


def _selected_bbox_pixels(image, detection):
    canvas = _draw_boxes(image, [detection], selected_index=0)
    mask = np.all(canvas == np.array([0, 255, 0], dtype=np.uint8), axis=2)
    return mask


def test_yunet_xywh_is_converted_by_extractor(monkeypatch, tmp_path):
    """Regressao do bug: [10,20,30,40] nao pode virar x1,y1,x2,y2."""
    from src.embedders import auraface as auraface_module

    class FakeSession:
        def __init__(self):
            self.inputs = []

        def get_inputs(self):
            return [type("Input", (), {"name": "input"})()]

        def get_outputs(self):
            return [type("Output", (), {"name": "embedding"})()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, names, feed):
            del names
            tensor = np.asarray(feed["input"])
            self.inputs.append(tensor)
            return [np.ones((tensor.shape[0], 512), dtype=np.float32)]

    class FakeDetector:
        def setInputSize(self, size):
            pass

        def detect(self, image):
            del image
            kps = [
                38.2946, 51.6963, 73.5318, 51.5014, 56.0252,
                71.7366, 41.5493, 92.3655, 70.7299, 92.2041,
            ]
            face = np.array([10, 20, 30, 40, *kps, 0.98], dtype=np.float32)
            return 1, face.reshape(1, -1)

    aura = tmp_path / "aura.onnx"
    yunet = tmp_path / "yunet.onnx"
    aura.write_bytes(b"")
    yunet.write_bytes(b"")
    monkeypatch.setattr(auraface_module.ort, "InferenceSession", lambda *a, **k: FakeSession())
    monkeypatch.setattr(
        auraface_module.cv2.FaceDetectorYN, "create", lambda *a, **k: FakeDetector()
    )

    extractor = auraface_module.AuraFaceExtractor(
        auraface_model_path=aura, yunet_model_path=yunet
    )
    detections = extractor.extract(np.full((112, 112, 3), 128, dtype=np.uint8))

    assert len(detections) == 1
    assert detections[0].bbox.tolist() == [10.0, 20.0, 40.0, 60.0]


def test_draw_boxes_uses_xyxy_corners_verbatim():
    """Se bbox e XYXY, os pixels verdes devem ir ate (40,60), nao ate (30,40)."""
    image = np.zeros((80, 100, 3), dtype=np.uint8)
    detection = FaceDetection(
        embedding=np.ones(2, dtype=np.float32),
        bbox=np.array([10, 20, 40, 60], dtype=np.float32),
        det_score=0.9,
    )

    mask = _selected_bbox_pixels(image, detection)
    ys, xs = np.where(mask)
    assert xs.size > 0 and ys.size > 0
    assert xs.max() >= 38 and ys.max() >= 58
    assert xs.max() <= 40 and ys.max() <= 60
