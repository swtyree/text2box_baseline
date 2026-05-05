from __future__ import annotations

from textwrap import dedent

from .types import ModelRequest


def build_prompt(request: ModelRequest) -> str:
    fx = request.intrinsics[0]
    height = request.height
    pixel_span_example = max(1, int(0.2 * height))
    radius_example_m = 0.06
    distance_example_m = round(fx * (2 * radius_example_m) / pixel_span_example, 1)
    return dedent(
        f"""
        Find the object described by the query in the image and estimate its 2D bounding box and 3D location and size.

        Query: {request.query}
        Image: {request.width}x{height} pixels
        Camera [fx, fy, cx, cy]: {request.intrinsics}

        Return ONLY a JSON object with this exact schema (no markdown, no explanation):
        {{
          "detections": [
            {{
              "object_name": "string",
              "bbox_2d_norm_1000": [ymin, xmin, ymax, xmax],
              "object_center_2d_norm_1000": [y, x],
              "object_radius": 0.0,
              "object_distance": 0.0,
              "confidence": 0.0
            }}
          ]
        }}

        Rules:
        1. Return at most one detection for the queried object.
        2. bbox_2d_norm_1000: [ymin, xmin, ymax, xmax] each in 0..1000 (0=top-left, 1000=bottom-right). Include occluded extent.
        3. object_center_2d_norm_1000: [y, x] in 0..1000 — the 2D projection of the 3D bounding sphere center.
           Include the full occluded extent when estimating the center (not just the visible portion).
        4. object_radius: radius of the 3D bounding sphere centered on the object center, in meters.
           Estimate from the object's real-world size (e.g. a soda can ≈ 0.065 m; a mug ≈ 0.055 m; a cereal box ≈ 0.15 m).
        5. object_distance: distance from the camera optical center to the 3D object center, in meters (must be positive).
           Use the pinhole depth formula: distance ≈ fx × (2 × object_radius) / pixel_span,
           where pixel_span is the object's apparent diameter in pixels.
           - fx = {fx:.1f} (from the intrinsics above).
           - pixel_span = (apparent object diameter in norm units) / 1000 × image_height_px (or width, whichever fits better).
           - Example: object spans 200 norm units on a {height}px image → pixel_span = {pixel_span_example} px;
             if radius ≈ {radius_example_m} m → distance ≈ {fx:.0f} × {2 * radius_example_m} / {pixel_span_example} ≈ {distance_example_m} m.
        6. If the object is not visible, return {{"detections": []}}.
        """
    ).strip()
