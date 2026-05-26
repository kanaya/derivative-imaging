#!/usr/bin/env python3
"""JPEG / PNG 画像を読み込んでウィンドウに表示する。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}
WHITE_BGR = (255, 255, 255)
DEFAULT_CIRCLE_RADIUS = 500
DEFAULT_CIRCLE_THICKNESS = 6
CANNY_THRESHOLD1 = 50
CANNY_THRESHOLD2 = 150


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="画像ファイルを読み込み、ウィンドウに表示します。",
    )
    parser.add_argument(
        "image",
        type=Path,
        help="表示する画像のパス（JPEG または PNG）",
    )
    parser.add_argument(
        "--circle-radius",
        type=int,
        default=DEFAULT_CIRCLE_RADIUS,
        metavar="PX",
        help=f"クリック位置に描く円の半径（既定: {DEFAULT_CIRCLE_RADIUS}）",
    )
    return parser.parse_args(argv)


def validate_image_path(path: Path) -> None:
    if not path.is_file():
        print(f"エラー: ファイルが見つかりません: {path}", file=sys.stderr)
        sys.exit(1)

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        print(
            f"エラー: 対応形式は JPEG / PNG です（拡張子: {', '.join(sorted(SUPPORTED_SUFFIXES))}）",
            file=sys.stderr,
        )
        sys.exit(1)


def extract_edges(gray: np.ndarray) -> np.ndarray:
    edges = cv2.Canny(gray, CANNY_THRESHOLD1, CANNY_THRESHOLD2)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def apply_edge_in_circle(
    source: np.ndarray,
    display: np.ndarray,
    center: tuple[int, int],
    radius: int,
) -> None:
    mask = np.zeros(source.shape[:2], dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, thickness=-1)

    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    edges_bgr = extract_edges(gray)
    cv2.copyTo(edges_bgr, mask, display)


def make_mouse_callback(
    source: np.ndarray,
    display: np.ndarray,
    window_name: str,
    radius: int,
) -> Any:
    def on_mouse(event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        center = (x, y)
        apply_edge_in_circle(source, display, center, radius)
        cv2.circle(
            display,
            center,
            radius,
            WHITE_BGR,
            DEFAULT_CIRCLE_THICKNESS,
        )
        cv2.imshow(window_name, display)

    return on_mouse


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    image_path = args.image.resolve()
    validate_image_path(image_path)

    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        print(
            f"エラー: 画像を読み込めませんでした: {image_path}",
            file=sys.stderr,
        )
        sys.exit(1)

    window_name = f"derivative — {image_path.name}"
    display = image.copy()
    cv2.imshow(window_name, display)
    cv2.setMouseCallback(
        window_name,
        make_mouse_callback(image, display, window_name, args.circle_radius),
    )
    print(
        "画像をクリックすると、円の内側にエッジ抽出を適用し、"
        "白い円で囲みます。任意のキーを押すとウィンドウを閉じます。",
    )
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
