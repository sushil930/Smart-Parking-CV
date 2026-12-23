"""Interactive OpenCV polygon annotator for defining parking slot ROIs.

Run locally on a single overhead parking-lot image (uses <50 MB RAM):
    python src/annotate_slots.py --image data/sample_frame.jpg --out data/slots.json

Controls:
    Left Click : Add polygon corner (4 clicks automatically complete one slot)
    u          : Undo last point (or delete last completed slot if no active points)
    r          : Reset all slots
    s          : Save slots.json
    q / ESC    : Quit without saving (press 's' first to save)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


class SlotAnnotator:
    def __init__(self, image_path: Path, output_path: Path, existing_path: Path | None = None) -> None:
        self.image_path = image_path
        self.output_path = output_path
        self.base_image = cv2.imread(str(image_path))
        if self.base_image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        self.height, self.width = self.base_image.shape[:2]
        self.slots: List[Dict] = []
        self.current_points: List[Tuple[int, int]] = []

        if existing_path and existing_path.exists():
            data = json.loads(existing_path.read_text(encoding="utf-8"))
            self.slots = data.get("slots", [])
            print(f"Loaded {len(self.slots)} existing slots from {existing_path}")

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_points.append((int(x), int(y)))
            if len(self.current_points) == 4:
                slot_id = f"S{len(self.slots) + 1:02d}"
                self.slots.append({"id": slot_id, "points": self.current_points.copy()})
                self.current_points.clear()
                print(f"Added {slot_id} (total: {len(self.slots)})")

    def _render(self) -> np.ndarray:
        canvas = self.base_image.copy()

        # Draw completed slots
        for slot in self.slots:
            pts = np.array(slot["points"], dtype=np.int32)
            cv2.polylines(canvas, [pts], isClosed=True, color=(0, 200, 100), thickness=2)
            cx, cy = int(pts[:, 0].mean()), int(pts[:, 1].mean())
            cv2.putText(
                canvas,
                slot["id"],
                (cx - 14, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Draw in-progress points
        for idx, pt in enumerate(self.current_points):
            cv2.circle(canvas, pt, 5, (0, 165, 255), -1)
            if idx > 0:
                cv2.line(canvas, self.current_points[idx - 1], pt, (0, 165, 255), 2)

        # HUD instructions
        hud = f"Slots: {len(self.slots)} | Click 4 corners | [u] Undo  [r] Reset  [s] Save  [q] Quit"
        cv2.rectangle(canvas, (10, 10), (min(self.width - 10, 740), 42), (20, 24, 32), -1)
        cv2.putText(canvas, hud, (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return canvas

    def save(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "source_image": self.image_path.name,
            "image_width": self.width,
            "image_height": self.height,
            "slots": self.slots,
        }
        self.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved {len(self.slots)} slot polygons to {self.output_path}")

    def run(self) -> None:
        window_name = "Project 38 - Parking Slot Polygon Annotator"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self._mouse_callback)

        while True:
            cv2.imshow(window_name, self._render())
            key = cv2.waitKey(20) & 0xFF

            if key == ord("u"):
                if self.current_points:
                    self.current_points.pop()
                elif self.slots:
                    removed = self.slots.pop()
                    print(f"Removed {removed['id']}")
            elif key == ord("r"):
                self.current_points.clear()
                self.slots.clear()
                print("Cleared all slots.")
            elif key == ord("s"):
                self.save()
            elif key in (ord("q"), 27):
                break

        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Annotate parking slot polygons on a camera frame.")
    parser.add_argument("--image", type=Path, required=True, help="Path to a single overhead parking lot image.")
    parser.add_argument("--out", type=Path, default=Path("data/slots.json"), help="Output JSON path.")
    parser.add_argument("--existing", type=Path, default=None, help="Optional existing slots.json to resume editing.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    annotator = SlotAnnotator(args.image, args.out, args.existing)
    annotator.run()
