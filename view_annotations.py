import json
import sys
from pathlib import Path

import cv2
import numpy as np

_CLASS_PALETTE: list[tuple[int, int, int]] = [
    (0, 220, 0),
    (0, 100, 255),
    (255, 100, 0),
    (255, 0, 220),
    (0, 220, 220),
    (220, 220, 0),
    (150, 0, 255),
    (0, 180, 120),
]


class SegmentationViewer:
    def __init__(self, image_path: str, label_path: str | None = None) -> None:
        source_path = Path(image_path)
        self._manual_label_path = Path(label_path) if label_path is not None else None
        self.image_paths = self._collect_image_paths(source_path)
        self.image_index = 0
        self.img_path = self.image_paths[self.image_index]
        self.original_img = np.zeros((1, 1, 3), dtype=np.uint8)
        self.h = 1
        self.w = 1
        self.lbl_path = self.img_path.parent.parent / "labels" / f"{self.img_path.stem}.txt"

        self.window_name = "YOLO Segmentation Viewer"
        self.sidebar_width = 220
        self.view_w = 1000
        self.view_h = 700

        self.zoom = 1.0
        self.zoom_min = 0.25
        self.zoom_max = 8.0
        self.pan_x = 0
        self.pan_y = 0

        self.polygons: list[tuple[int, list[tuple[float, float]]]] = []
        self.current_polygon: list[tuple[float, float]] = []
        self.button_rects: dict[str, tuple[int, int, int, int]] = {}
        self.is_dirty = False

        self.classes: list[str] = self._load_classes()
        self.selected_class_id: int = 0
        self.selected_polygon_idx: int | None = None

        self.should_exit = False
        self.dragging_pan = False
        self.last_mouse_x = 0
        self.last_mouse_y = 0

        self.load_current_image(reset_view=True)

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.view_w + self.sidebar_width, self.view_h + 80)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

    @staticmethod
    def _load_classes() -> list[str]:
        classes_path = Path(__file__).parent / "classes.json"
        if classes_path.exists():
            with open(classes_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return [str(c) for c in data]
        return ["class_0"]

    def _polygon_at_screen_pos(self, sx: int, sy: int) -> int | None:
        for i, (_, coords) in enumerate(self.polygons):
            pts = np.array(
                [
                    [int(x * self.w * self.zoom) - self.pan_x, int(y * self.h * self.zoom) - self.pan_y]
                    for x, y in coords
                ],
                dtype=np.int32,
            )
            if len(pts) >= 3:
                dist = cv2.pointPolygonTest(pts, (float(sx), float(sy)), False)
                if dist >= 0:
                    return i
        return None

    @staticmethod
    def _collect_image_paths(source_path: Path) -> list[Path]:
        valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        if source_path.is_dir():
            paths = sorted([p for p in source_path.iterdir() if p.is_file() and p.suffix.lower() in valid_exts])
            if not paths:
                raise FileNotFoundError(f"No supported images found in folder: {source_path}")
            return paths

        if source_path.exists() and source_path.is_file():
            return [source_path]

        raise FileNotFoundError(f"Image or folder not found: {source_path}")

    def load_current_image(self, reset_view: bool) -> None:
        self.img_path = self.image_paths[self.image_index]
        self.original_img = cv2.imread(str(self.img_path))
        if self.original_img is None:
            raise FileNotFoundError(f"Image not found or unreadable: {self.img_path}")

        self.h, self.w = self.original_img.shape[:2]
        if self._manual_label_path is None or len(self.image_paths) > 1:
            self.lbl_path = self.img_path.parent.parent / "labels" / f"{self.img_path.stem}.txt"
        else:
            self.lbl_path = self._manual_label_path

        if reset_view:
            self.zoom = 1.0
            self.pan_x = 0
            self.pan_y = 0

        self.current_polygon = []
        self.selected_polygon_idx = None
        self.load_annotations()
        self.is_dirty = False

    def _move_image(self, step: int) -> None:
        if len(self.image_paths) <= 1:
            return

        if self.is_dirty:
            # Auto-save before navigation so edits are not lost while browsing.
            self.save_annotations()

        self.image_index = (self.image_index + step) % len(self.image_paths)
        self.load_current_image(reset_view=True)
        print(
            f"Showing {self.image_index + 1}/{len(self.image_paths)}: {self.img_path.name}"
        )

    def load_annotations(self) -> None:
        self.polygons = []
        if not self.lbl_path.exists():
            print(f"No label file found: {self.lbl_path}")
            return

        with open(self.lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 7:
                    continue
                try:
                    class_id = int(parts[0])
                    coords: list[tuple[float, float]] = []
                    for i in range(1, len(parts), 2):
                        if i + 1 < len(parts):
                            x = float(parts[i])
                            y = float(parts[i + 1])
                            coords.append((x, y))
                    if coords:
                        self.polygons.append((class_id, coords))
                except ValueError:
                    continue

        print(f"Loaded {self.lbl_path.name} with {len(self.polygons)} polygons")

    def save_annotations(self) -> None:
        self.lbl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lbl_path, "w", encoding="utf-8") as f:
            for class_id, coords in self.polygons:
                line = str(class_id)
                for x, y in coords:
                    line += f" {x:.6f} {y:.6f}"
                f.write(line + "\n")
        self.is_dirty = False
        print(f"Saved {len(self.polygons)} polygons to {self.lbl_path}")

    def _zoomed_size(self) -> tuple[int, int]:
        zw = max(1, int(self.w * self.zoom))
        zh = max(1, int(self.h * self.zoom))
        return zw, zh

    def _clamp_pan(self) -> None:
        zw, zh = self._zoomed_size()
        max_pan_x = max(0, zw - self.view_w)
        max_pan_y = max(0, zh - self.view_h)
        self.pan_x = int(max(0, min(self.pan_x, max_pan_x)))
        self.pan_y = int(max(0, min(self.pan_y, max_pan_y)))

    def _screen_to_norm(self, x: int, y: int) -> tuple[float, float]:
        img_x = (x + self.pan_x) / self.zoom
        img_y = (y + self.pan_y) / self.zoom
        nx = max(0.0, min(1.0, img_x / self.w))
        ny = max(0.0, min(1.0, img_y / self.h))
        return nx, ny

    def _apply_zoom_at_cursor(self, x: int, y: int, zoom_in: bool) -> None:
        old_zoom = self.zoom
        if zoom_in:
            self.zoom = min(self.zoom_max, self.zoom * 1.15)
        else:
            self.zoom = max(self.zoom_min, self.zoom / 1.15)

        if abs(self.zoom - old_zoom) < 1e-9:
            return

        # Keep cursor target stable while zooming.
        img_x = (x + self.pan_x) / old_zoom
        img_y = (y + self.pan_y) / old_zoom
        self.pan_x = int(img_x * self.zoom - x)
        self.pan_y = int(img_y * self.zoom - y)
        self._clamp_pan()

    def _handle_button_click(self, x: int, y: int) -> bool:
        for action, (x1, y1, x2, y2) in self.button_rects.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if action == "save":
                    self.save_annotations()
                elif action == "prev":
                    self._move_image(-1)
                elif action == "next":
                    self._move_image(1)
                elif action == "undo":
                    if self.current_polygon:
                        self.current_polygon.pop()
                        self.is_dirty = True
                        print(f"Removed last point. Remaining points: {len(self.current_polygon)}")
                    elif self.polygons:
                        self.polygons.pop()
                        self.is_dirty = True
                        print(f"Undid last polygon. Remaining polygons: {len(self.polygons)}")
                    else:
                        print("Nothing to undo")
                elif action == "reset":
                    self.current_polygon = []
                    self.load_annotations()
                    self.is_dirty = False
                    print("Reset to file")
                elif action == "close":
                    self.should_exit = True
                elif action.startswith("class_"):
                    class_idx = int(action.split("_", 1)[1])
                    self.selected_class_id = class_idx
                    cname = self.classes[class_idx] if class_idx < len(self.classes) else str(class_idx)
                    if self.selected_polygon_idx is not None:
                        pid = self.selected_polygon_idx
                        if pid < len(self.polygons):
                            self.polygons[pid] = (class_idx, self.polygons[pid][1])
                            self.is_dirty = True
                            print(f"Reclassified polygon {pid} → class {class_idx} ({cname})")
                    else:
                        print(f"Active class set to {class_idx} ({cname})")
                return True
        return False

    def mouse_callback(self, event: int, x: int, y: int, flags: int, param: object) -> None:
        # Sidebar actions.
        if event == cv2.EVENT_LBUTTONDOWN and x >= self.view_w:
            self._handle_button_click(x, y)
            return

        # Ignore clicks outside image panel.
        if x < 0 or x >= self.view_w or y < 0 or y >= self.view_h:
            return

        if event == cv2.EVENT_MOUSEWHEEL:
            self._apply_zoom_at_cursor(x, y, zoom_in=flags > 0)
            return

        if event == cv2.EVENT_MBUTTONDOWN:
            self.dragging_pan = True
            self.last_mouse_x = x
            self.last_mouse_y = y
            return

        if event == cv2.EVENT_MBUTTONUP:
            self.dragging_pan = False
            return

        if event == cv2.EVENT_MOUSEMOVE and self.dragging_pan:
            dx = x - self.last_mouse_x
            dy = y - self.last_mouse_y
            self.pan_x -= dx
            self.pan_y -= dy
            self.last_mouse_x = x
            self.last_mouse_y = y
            self._clamp_pan()
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if not self.current_polygon:
                hit = self._polygon_at_screen_pos(x, y)
                if hit is not None:
                    self.selected_polygon_idx = hit
                    cid = self.polygons[hit][0]
                    cname = self.classes[cid] if cid < len(self.classes) else str(cid)
                    print(f"Selected polygon {hit} (class {cid}: {cname}) — click a class button to reclassify")
                    return
                self.selected_polygon_idx = None
            nx, ny = self._screen_to_norm(x, y)
            self.current_polygon.append((nx, ny))
            self.is_dirty = True
            print(f"Added point: ({nx:.4f}, {ny:.4f})")
            return

        if event == cv2.EVENT_RBUTTONDOWN:
            if len(self.current_polygon) >= 3:
                self.polygons.append((self.selected_class_id, self.current_polygon.copy()))
                self.is_dirty = True
                cname = self.classes[self.selected_class_id] if self.selected_class_id < len(self.classes) else str(self.selected_class_id)
                print(f"Completed polygon with {len(self.current_polygon)} points, class: {cname}")
                self.current_polygon = []
            else:
                print(f"Need at least 3 points (current: {len(self.current_polygon)})")

    def draw_frame(self) -> None:
        zw, zh = self._zoomed_size()
        zoomed = cv2.resize(self.original_img, (zw, zh), interpolation=cv2.INTER_LINEAR)

        # Draw saved polygons on zoomed image.
        for i, (class_id, coords) in enumerate(self.polygons):
            color = _CLASS_PALETTE[class_id % len(_CLASS_PALETTE)]
            pts = np.array(
                [[int(x * self.w * self.zoom), int(y * self.h * self.zoom)] for x, y in coords],
                dtype=np.int32,
            )
            if len(pts) >= 3:
                if i == self.selected_polygon_idx:
                    cv2.polylines(zoomed, [pts], True, (0, 255, 255), 4)
                cv2.polylines(zoomed, [pts], True, color, 2)
                # Class label near centroid.
                cx = int(sum(p[0] for p in pts) / len(pts))
                cy = int(sum(p[1] for p in pts) / len(pts))
                label_text = self.classes[class_id] if class_id < len(self.classes) else str(class_id)
                if i == self.selected_polygon_idx:
                    label_text = f"[{label_text}]"
                (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                lx = max(0, cx - tw // 2)
                ly = max(th + 4, cy)
                cv2.rectangle(zoomed, (lx - 2, ly - th - 2), (lx + tw + 2, ly + 2), (20, 20, 20), -1)
                cv2.putText(zoomed, label_text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        # Draw in-progress polygon.
        if self.current_polygon:
            pts = np.array(
                [[int(x * self.w * self.zoom), int(y * self.h * self.zoom)] for x, y in self.current_polygon],
                dtype=np.int32,
            )
            active_color = _CLASS_PALETTE[self.selected_class_id % len(_CLASS_PALETTE)]
            cv2.polylines(zoomed, [pts], False, active_color, 2)
            for px, py in pts:
                cv2.circle(zoomed, (int(px), int(py)), 3, active_color, -1)

        self._clamp_pan()

        x1 = self.pan_x
        y1 = self.pan_y
        x2 = min(zw, x1 + self.view_w)
        y2 = min(zh, y1 + self.view_h)

        crop = zoomed[y1:y2, x1:x2]
        image_panel = np.zeros((self.view_h, self.view_w, 3), dtype=np.uint8)
        image_panel[: crop.shape[0], : crop.shape[1]] = crop

        canvas_h = self.view_h + 80
        canvas_w = self.view_w + self.sidebar_width
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        canvas[: self.view_h, : self.view_w] = image_panel

        # Fixed sidebar (never scales with zoom).
        sidebar = canvas[: self.view_h, self.view_w :]
        cv2.rectangle(sidebar, (0, 0), (self.sidebar_width, self.view_h), (35, 35, 35), -1)
        cv2.rectangle(sidebar, (0, 0), (self.sidebar_width - 1, self.view_h - 1), (90, 90, 90), 1)

        action_buttons = [
            ("save", "SAVE [S]", 20),
            ("prev", "<- PREV", 75),
            ("next", "NEXT ->", 130),
            ("undo", "UNDO [U]", 185),
            ("reset", "RESET [R]", 240),
            ("close", "CLOSE [Q]", 295),
        ]
        self.button_rects = {}
        for key, label, y in action_buttons:
            bx1, by1 = self.view_w + 12, y
            bx2, by2 = self.view_w + self.sidebar_width - 12, y + 42
            self.button_rects[key] = (bx1, by1, bx2, by2)

            cv2.rectangle(sidebar, (12, y), (self.sidebar_width - 12, y + 42), (68, 68, 180), -1)
            cv2.rectangle(sidebar, (12, y), (self.sidebar_width - 12, y + 42), (150, 150, 255), 1)
            cv2.putText(
                sidebar,
                label,
                (20, y + 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )

        # Class selector section.
        cv2.line(sidebar, (8, 348), (self.sidebar_width - 8, 348), (90, 90, 90), 1)
        cv2.putText(sidebar, "CLASSES", (12, 366), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
        class_btn_start = 375
        for ci, cname in enumerate(self.classes):
            btn_y = class_btn_start + ci * 38
            if btn_y + 32 > self.view_h - 65:
                break
            is_active = ci == self.selected_class_id
            color = _CLASS_PALETTE[ci % len(_CLASS_PALETTE)]
            bg_color = (55, 100, 55) if is_active else (55, 55, 55)
            border_color = color if is_active else (110, 110, 110)
            bx1, by1 = self.view_w + 12, btn_y
            bx2, by2 = self.view_w + self.sidebar_width - 12, btn_y + 32
            self.button_rects[f"class_{ci}"] = (bx1, by1, bx2, by2)
            cv2.rectangle(sidebar, (12, btn_y), (self.sidebar_width - 12, btn_y + 32), bg_color, -1)
            cv2.rectangle(sidebar, (12, btn_y), (self.sidebar_width - 12, btn_y + 32), border_color, 2 if is_active else 1)
            cv2.circle(sidebar, (23, btn_y + 16), 6, color, -1)
            display = cname if len(cname) <= 14 else cname[:13] + "~"
            cv2.putText(sidebar, display, (35, btn_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)

        cv2.putText(sidebar, f"Zoom: {self.zoom:.2f}x", (12, self.view_h - 54), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)
        cv2.putText(sidebar, f"Pan: {self.pan_x},{self.pan_y}", (12, self.view_h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 210, 210), 1)
        cv2.putText(sidebar, f"Polygons: {len(self.polygons)}", (12, self.view_h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 120), 1)

        idx_text = f"Image {self.image_index + 1}/{len(self.image_paths)}"
        cv2.putText(canvas, idx_text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.putText(canvas, self.img_path.name, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            "LMB: add point / select poly | RMB: finish | ESC: deselect | Left/Right: image | S/U/R/Q",
            (10, self.view_h + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (210, 210, 210),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(self.window_name, canvas)

    def run(self) -> None:
        print("Segmentation viewer started")
        print("LMB add point, RMB finish polygon, MMB drag pan, Wheel zoom, Left/Right image, S/U/R/Q shortcuts")

        left_keys = {81, 2424832}
        up_keys = {82, 2490368}
        right_keys = {83, 2555904}
        down_keys = {84, 2621440}

        while not self.should_exit:
            try:
                visible = cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE)
                if visible < 1:
                    break
            except cv2.error:
                break

            self.draw_frame()
            key = cv2.waitKeyEx(16)
            low_key = key & 0xFF

            if key == -1:
                continue
            if low_key == ord("q"):
                self.should_exit = True
            elif low_key == 27:  # ESC
                if self.selected_polygon_idx is not None:
                    self.selected_polygon_idx = None
                elif self.current_polygon:
                    self.current_polygon = []
                else:
                    self.should_exit = True
            elif low_key == ord("s"):
                self.save_annotations()
            elif low_key == ord("u"):
                if self.current_polygon:
                    self.current_polygon.pop()
                    self.is_dirty = True
                elif self.polygons:
                    self.polygons.pop()
                    self.is_dirty = True
            elif low_key == ord("r"):
                self.current_polygon = []
                self.load_annotations()
                self.is_dirty = False
            elif key in left_keys:
                if len(self.image_paths) > 1:
                    self._move_image(-1)
                else:
                    self.pan_x -= 40
                    self._clamp_pan()
            elif key in up_keys:
                self.pan_y -= 40
                self._clamp_pan()
            elif key in right_keys:
                if len(self.image_paths) > 1:
                    self._move_image(1)
                else:
                    self.pan_x += 40
                    self._clamp_pan()
            elif key in down_keys:
                self.pan_y += 40
                self._clamp_pan()

        cv2.destroyAllWindows()
        print("Viewer closed")


class AnnotationViewer:
    def __init__(self, image_path: str, label_path: str | None = None) -> None:
        self.image_path = image_path

    def run(self) -> None:
        print("Bounding box mode is not implemented in this script. Use segmentation mode.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python view_annotations.py <image_or_folder_path> [--seg|--bbox]")
        sys.exit(1)

    img_path = sys.argv[1]
    mode = "bbox" if "--bbox" in sys.argv else "seg"

    try:
        if mode == "seg":
            viewer = SegmentationViewer(img_path)
        else:
            viewer = AnnotationViewer(img_path)
        viewer.run()
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error: {exc}")
        raise
