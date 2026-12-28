import argparse
import os
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw, ImageFont, ImageOps
import math
import io
import json
import zlib
from functools import partial
import numpy as np
from tqdm import tqdm
from Utilities import rename_images_in_input_folder, extract_number

WATERMARK_TEXT = "SAMPLE"
CAPTION_TEXT = ("WHEN YOU SEE IT", "YOU WILL KNOW")
# Fixed seed so randomized distortions are reproducible across regenerations.
DISTORTION_SEED = 12345

METHOD_NAMES = [
    "rotation", "scale", "blur", "mirror", "distort_color", "compression", "crop_rotation",
    "noise", "watermark", "crop", "overlay", "collage", "occlusion", "patch_shuffle",
    "perspective", "elastic", "pixelate", "caption", "solarize", "posterize",
    "channel_shuffle", "double_compression",
]


def load_font(size):
    for candidate in ("DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_centered_text(draw, text, font, box, fill):
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    x = box[0] + (box[2] - box[0] - (right - left)) // 2 - left
    y = box[1] + (box[3] - box[1] - (bottom - top)) // 2 - top
    draw.text((x, y), text, font=font, fill=fill)


def perspective_coeffs(target_quad, source_quad):
    """Coefficients mapping output coords back to input coords for Image.PERSPECTIVE."""
    matrix = []
    for (x, y), (u, v) in zip(target_quad, source_quad):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(source_quad, dtype=np.float64).reshape(8)
    return np.linalg.lstsq(a, b, rcond=None)[0]


def param_tag(param):
    return str(param).replace('.', '_')


def rotated_rect_with_max_area(w, h, angle):
    """
    Given a rectangle of size wxh that has been rotated by 'angle' (in radians),
    computes the width and height of the largest possible axis-aligned rectangle (maximal area)
    within the rotated rectangle.
    """
    if w <= 0 or h <= 0:
        return 0, 0

    width_is_longer = w >= h
    side_long, side_short = (w, h) if width_is_longer else (h, w)

    # since the solutions for angle, -angle and 180-angle are all the same,
    # it suffices to look at the first quadrant and the absolute values of sin,cos:
    sin_a, cos_a = abs(math.sin(angle)), abs(math.cos(angle))
    if side_short <= 2. * sin_a * cos_a * side_long or abs(sin_a - cos_a) < 1e-10:
        # half constrained case: two crop corners touch the longer side,
        # the other two corners are on the mid-line parallel to the longer line
        x = 0.5 * side_short
        wr, hr = (x / sin_a, x / cos_a) if width_is_longer else (x / cos_a, x / sin_a)
    else:
        # fully constrained case: crop touches all 4 sides
        cos_2a = cos_a * cos_a - sin_a * sin_a
        wr, hr = (w * cos_a - h * sin_a) / cos_2a, (h * cos_a - w * sin_a) / cos_2a

    return wr, hr


def crop_to_content(img, degrees):
    """Rotate and crop the image to remove black borders."""
    radians = math.radians(degrees)
    w, h = img.size
    rotated_img = img.rotate(degrees, expand=True)
    rotated_w, rotated_h = rotated_img.size
    new_w, new_h = rotated_rect_with_max_area(w, h, radians)
    left = (rotated_w - new_w) / 2
    top = (rotated_h - new_h) / 2
    return rotated_img.crop((left, top, left + new_w, top + new_h))


def pick_distractor(files, index, offset=0, exclude=None):
    # Deterministic stride so each query gets a stable, non-identical partner.
    position = index * 7 + offset + 1
    for step in range(len(files)):
        candidate = files[(position + step) % len(files)]
        if candidate != exclude:
            return candidate
    raise ValueError("No distractor available besides the query image itself")


# Every transform has the signature transform(img, param, rng, distractor), where
# distractor(offset) returns the path of a deterministic partner image.

def _rotate(img, degree, rng, distractor):
    return img.rotate(degree, expand=True)


def _mirror(img, param, rng, distractor):
    return img.transpose(Image.FLIP_LEFT_RIGHT)


def _scale(img, factor, rng, distractor):
    return img.resize((int(img.width * factor), int(img.height * factor)))


def _blur(img, radius, rng, distractor):
    return img.filter(ImageFilter.GaussianBlur(radius))


def _color_distortion(img, factor, rng, distractor):
    return ImageEnhance.Color(img).enhance(factor)


def _compression(img, quality, rng, distractor):
    # The JPEG quality is applied when the result is encoded, see save_options().
    return img


def _crop_rotation(img, degree, rng, distractor):
    return crop_to_content(img, degree)


def _noise(img, sigma, rng, distractor):
    array = np.asarray(img.convert("RGB"), dtype=np.float32)
    noisy = np.clip(array + rng.normal(0.0, sigma, array.shape), 0, 255)
    return Image.fromarray(noisy.astype(np.uint8))


def _watermark(img, opacity, rng, distractor):
    base = img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_font(max(12, int(min(base.size) * 0.15)))
    draw_centered_text(draw, WATERMARK_TEXT, font, (0, 0, base.width, base.height),
                       (255, 255, 255, int(255 * opacity)))
    return Image.alpha_composite(base, overlay).convert("RGB")


def _crop(img, fraction, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    scale = math.sqrt(fraction)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    left, top = (w - nw) // 2, (h - nh) // 2
    return base.crop((left, top, left + nw, top + nh))


def _overlay(img, alpha, rng, distractor):
    base = img.convert("RGB")
    with Image.open(distractor(0)) as raw:
        partner = raw.convert("RGB").resize(base.size)
    return Image.blend(base, partner, alpha)


def _collage(img, grid, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    cw, ch = max(1, w // grid), max(1, h // grid)
    canvas = Image.new("RGB", (cw * grid, ch * grid))
    slot = int(rng.integers(0, grid * grid))
    for cell in range(grid * grid):
        if cell == slot:
            tile = base.resize((cw, ch))
        else:
            with Image.open(distractor(cell)) as raw:
                tile = raw.convert("RGB").resize((cw, ch))
        canvas.paste(tile, ((cell % grid) * cw, (cell // grid) * ch))
    return canvas


def _occlusion(img, fraction, rng, distractor, boxes=5):
    base = img.convert("RGB").copy()
    draw = ImageDraw.Draw(base)
    w, h = base.size
    per_box = fraction * w * h / boxes
    for _ in range(boxes):
        bw = int(min(w, max(8, math.sqrt(per_box * rng.uniform(0.5, 2.0)))))
        bh = int(min(h, max(8, per_box / max(1, bw))))
        x = int(rng.integers(0, max(1, w - bw)))
        y = int(rng.integers(0, max(1, h - bh)))
        fill = tuple(int(c) for c in rng.integers(0, 256, 3))
        draw.rectangle([x, y, x + bw, y + bh], fill=fill)
    return base


def _patch_shuffle(img, grid, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    xs = [round(w * i / grid) for i in range(grid + 1)]
    ys = [round(h * j / grid) for j in range(grid + 1)]
    tiles = [base.crop((xs[i], ys[j], xs[i + 1], ys[j + 1]))
             for j in range(grid) for i in range(grid)]

    order = rng.permutation(len(tiles))
    shuffled = Image.new("RGB", (w, h))
    for cell, source in enumerate(order):
        j, i = divmod(cell, grid)
        tile = tiles[int(source)].resize((xs[i + 1] - xs[i], ys[j + 1] - ys[j]))
        shuffled.paste(tile, (xs[i], ys[j]))
    return shuffled


def _perspective(img, magnitude, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    jitter = magnitude * min(w, h)
    source_quad = [(0, 0), (w, 0), (w, h), (0, h)]
    target_quad = [(x + rng.uniform(-jitter, jitter), y + rng.uniform(-jitter, jitter))
                   for x, y in source_quad]
    coeffs = perspective_coeffs(target_quad, source_quad)
    return base.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BICUBIC)


def _elastic(img, magnitude, rng, distractor, grid=8):
    base = img.convert("RGB")
    w, h = base.size
    jitter = magnitude * min(w, h)
    xs = [round(w * i / grid) for i in range(grid + 1)]
    ys = [round(h * j / grid) for j in range(grid + 1)]

    # Edge control points stay pinned so the frame keeps its rectangle.
    points = {}
    for i in range(grid + 1):
        for j in range(grid + 1):
            dx = 0 if i in (0, grid) else rng.uniform(-jitter, jitter)
            dy = 0 if j in (0, grid) else rng.uniform(-jitter, jitter)
            points[(i, j)] = (xs[i] + dx, ys[j] + dy)

    mesh = []
    for i in range(grid):
        for j in range(grid):
            nw, sw = points[(i, j)], points[(i, j + 1)]
            se, ne = points[(i + 1, j + 1)], points[(i + 1, j)]
            mesh.append(((xs[i], ys[j], xs[i + 1], ys[j + 1]),
                         (nw[0], nw[1], sw[0], sw[1], se[0], se[1], ne[0], ne[1])))
    return base.transform((w, h), Image.MESH, mesh, Image.BICUBIC)


def _pixelate(img, target, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    small = (max(1, target), max(1, int(target * h / w)))
    return base.resize(small, Image.BILINEAR).resize((w, h), Image.NEAREST)


def _caption(img, fraction, rng, distractor):
    base = img.convert("RGB")
    w, h = base.size
    band = max(8, int(h * fraction))
    draw = ImageDraw.Draw(base)
    font = load_font(max(10, int(band * 0.6)))
    for text, (y0, y1) in zip(CAPTION_TEXT, ((0, band), (h - band, h))):
        draw.rectangle([0, y0, w, y1], fill=(0, 0, 0))
        draw_centered_text(draw, text, font, (0, y0, w, y1), (255, 255, 255))
    return base


def _solarize(img, threshold, rng, distractor):
    return ImageOps.solarize(img.convert("RGB"), threshold)


def _posterize(img, bits, rng, distractor):
    return ImageOps.posterize(img.convert("RGB"), bits)


def _channel_shuffle(img, order, rng, distractor):
    channels = dict(zip("rgb", img.convert("RGB").split()))
    return Image.merge("RGB", tuple(channels[c] for c in order))


def _jpeg_roundtrip(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB")


def _double_compression(img, quality, rng, distractor):
    base = img.convert("RGB")
    once = _jpeg_roundtrip(base, quality)
    halved = once.resize((max(1, base.width // 2), max(1, base.height // 2)))
    return _jpeg_roundtrip(halved, quality).resize(base.size)


# Settings.json distortion key -> (file name suffix, transform).
DISTORTIONS = {
    "rotate": ("rotated-{}", _rotate),
    "mirror": ("mirrored", _mirror),
    "scale": ("scaled_{}", _scale),
    "blur": ("blurred-{}", _blur),
    "color_distortion": ("color-distorted{}", _color_distortion),
    "compression": ("compressed-{}", _compression),
    "crop_rotation": ("croprotated-{}degrees", _crop_rotation),
    "noise": ("noised-{}", _noise),
    "watermark": ("watermarked-{}", _watermark),
    "crop": ("cropped-{}", _crop),
    "overlay": ("overlaid-{}", _overlay),
    "collage": ("collaged-{}", _collage),
    "occlusion": ("occluded-{}", _occlusion),
    "patch_shuffle": ("patchshuffled-{}", _patch_shuffle),
    "perspective": ("warped-{}", _perspective),
    "elastic": ("elastic-{}", _elastic),
    "pixelate": ("pixelated-{}", _pixelate),
    "caption": ("captioned-{}", _caption),
    "solarize": ("solarized-{}", _solarize),
    "posterize": ("posterized-{}", _posterize),
    "channel_shuffle": ("channelshuffled-{}", _channel_shuffle),
    "double_compression": ("doublecompressed-{}", _double_compression),
}

# CLI method name -> Settings.json distortion key ("mirror" has no parameters).
METHOD_TO_SETTING = {
    "rotation": "rotate",
    "distort_color": "color_distortion",
}


def distortion_rng(folder, index):
    # Seeded per (folder, image) so images can be distorted independently and in parallel.
    return np.random.default_rng([DISTORTION_SEED, zlib.crc32(folder.encode()), index])


def apply_distortion(img, setting_key, param, index, distractor):
    folder = f"{setting_key}-{param_tag(param)}"
    return DISTORTIONS[setting_key][1](img, param, distortion_rng(folder, index), distractor)


def save_options(setting_key, param):
    # Outputs are .jpg files, so everything except "compression" uses PIL's default quality.
    return {"quality": param} if setting_key == "compression" else {}


def encode_jpeg(image, setting_key, param):
    """Encode a distorted image exactly as ImageDistorter would write it to disk."""
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", **save_options(setting_key, param))
    return buffer.getvalue()


class ImageDistorter():
    def __init__(self, method, amount, input_dirname, input_dir, output):
        self.method = method
        self.amount = amount
        self.input_dirname = input_dirname
        self.input_path = input_dir
        self.output = output
        self._distractors = None

        self.methods = {
            name: self.mirror if name == "mirror"
            else partial(self.run_distortion, METHOD_TO_SETTING.get(name, name))
            for name in METHOD_NAMES
        }

        rename_images_in_input_folder(self.input_path, input_dirname)
        self.distort()


    def distort(self):
        #check if input folder contains files
        if not os.path.exists(self.input_path):
            raise FileNotFoundError(f"The input folder {self.input_path}, defined in settings.json, does not exist.")
        if not os.listdir(self.input_path):
            raise FileNotFoundError(f"The folder {self.input_path}, defined in settings.json, is empty.")

        #check if output folder exists
        if not os.path.exists(self.output):
            raise FileNotFoundError(f"The file output folder {self.output}, defined in settigns.json, does not exists.")
        
        #check if output folder already exists otherwise create it
        self.output_path = os.path.join(self.output, self.input_dirname)
        if not os.path.exists(self.output_path):
            os.makedirs(self.output_path)

        if self.method == "all":
            for method_function in self.methods.values():
                method_function()
        elif self.method in self.methods:
            self.methods[self.method]()
        else:
            raise NotImplementedError(f"The method {self.method} is not implemented yet")
        
    def get_specific_output_path(self, method):
        specific_output_path = os.path.join(self.output_path, method)
        if os.path.exists(specific_output_path):
            print(f"The output folder {specific_output_path} already exists.\n If you want to regenerate the images, please delete the folder.")
            return None
        else:
            os.makedirs(specific_output_path)
            return specific_output_path
        
    def run_distortion(self, setting_key):
        """Write one folder per value configured under setting_key in Settings.json."""
        with open("Settings.json") as file:
            settings = json.load(file)
        suffix = DISTORTIONS[setting_key][0]
        files = sorted(os.listdir(self.input_path), key=extract_number)

        for param in settings["distortion_settings"][setting_key]:
            tag = param_tag(param)
            specific_output_path = self.get_specific_output_path(f"{setting_key}-{tag}")
            if specific_output_path is None:
                continue
            amount = self.amount

            for index, file in enumerate(tqdm(files, desc=f"Applying {setting_key} {param}")):
                if amount == 0:
                    break
                file_name, file_extension = os.path.splitext(file)
                source = os.path.join(self.input_path, file)
                with Image.open(source) as img:
                    result = apply_distortion(
                        img, setting_key, param, index,
                        lambda offset: pick_distractor(self.distractor_files(), index, offset, exclude=source),
                    )
                    result.save(
                        os.path.join(specific_output_path,
                                     f"{self.input_dirname}-{file_name}-{suffix.format(tag)}{file_extension}"),
                        **save_options(setting_key, param),
                    )
                amount -= 1

    def mirror(self):
        # Create output folder
        specific_output_path = self.get_specific_output_path("mirror")
        if specific_output_path is None:
            return
        amount = self.amount
        
        for file in tqdm(sorted(os.listdir(self.input_path), key=extract_number), desc="Mirroring images"):
            if amount == 0:
                break
            file_name, file_extension = os.path.splitext(file)
            with Image.open(os.path.join(self.input_path, file)) as img:
                mirrored_img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mirrored_img.save(os.path.join(specific_output_path, f"{self.input_dirname}-{file_name}-mirrored{file_extension}"))

            amount -= 1

    def distractor_files(self):
        if self._distractors is None:
            with open("Settings.json") as file:
                settings = json.load(file)
            folder = settings["distractor_directory"]
            self._distractors = [
                os.path.join(folder, name)
                for name in sorted(os.listdir(folder))
                if os.path.isfile(os.path.join(folder, name))
            ]
            if not self._distractors:
                raise FileNotFoundError(f"No distractor images found in {folder}")
        return self._distractors

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A framework to modifiy images for the test")
    
    # read in Settings.json to get the input folders
    with open("Settings.json") as file:
        settings = json.load(file)

    parser.add_argument('-m', '--method', type=str, choices=METHOD_NAMES + ["all"], default="all", help="Distortion method to be used on the images")
    parser.add_argument('-a', '--amount', type=int, default=-1, help="Amount of images to be edited for the test")
    parser.add_argument('-i', '--input', type=str, choices=settings["input_directories"].keys(), help="The folder containing the original images, you can add input folders in Settings.json")
    
    args = parser.parse_args()
    # check if the input folder is given
    if args.input is None:
        parser.error("You need to select an input folder with the -i option. Use -h for help.")
    
    image_distorter = ImageDistorter(args.method, args.amount, args.input, settings["input_directories"][args.input], settings["distorted_directory"])
