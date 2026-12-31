from PIL import Image, ImageFilter, ImageChops, ImageEnhance, ImageOps
import numpy as np
import os
import scipy.ndimage


def resize_image(image, width, height):
    image = image.resize((width, height))
    return image

def day_night(image):
    mean=np.mean(image)

    return (1.0-mean/255)*100.0

def weather_detection(image):
    img = image.convert("RGB").resize((640, 640))

    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    gray = np.asarray(img.convert("L"), dtype=np.float32)

    sand_ratio = np.mean((h >= 10) & (h <= 32) & (s >= 40) & (v >= 90))
    gray_median = np.median(gray)
    edge_mean = (np.abs(np.diff(gray, axis=1)).mean() +
                 np.abs(np.diff(gray, axis=0)).mean()) / 2
    val_mean = v.mean()
    sat_mean = s.mean()

    # 0 = clean, 1 = fog, 2 = rain, 3 = snow, 4 = sand
    if sand_ratio > 0.3:
        weather = 4
    elif gray_median <= 60:
        weather = 0
    elif edge_mean <= 0.99:
        weather = 1
    elif edge_mean <= 1.8:
        weather = 2 if gray_median <= 140 else 1
    elif val_mean <= 155:
        weather = 3 if sat_mean <= 10 else 2
    else:
        weather = 3

    is_day = 1 if day_night(v) < 50 else 0
    return is_day, weather

def test():
    file = open("../images/preprocesare/data", "r")
    data=file.read()
    data=data.split("\n")

    w_day = 0
    w_rain = 0
    w_snow = 0
    w_sand = 0
    w_fog = 0
    w_clean=0
    w_night=0

    g_snow=0
    g_sand=0
    g_fog=0
    g_rain=0
    g_clean=0

    total = -1
    rain = 0
    snow = 0
    sand = 0
    fog = 0
    clean=0
    night=0

    f = ["../images/preprocesare/test/Fog/Fog",
         "../images/preprocesare/test/Rain/Rain",
         "../images/preprocesare/test/Sand/Sand",
         "../images/preprocesare/test/Snow/Snow",
         "../images/preprocesare/test/clean"]

    for i in f:
        for e in os.scandir(i):
            if e.is_file():
                try:
                    if data[total]!= "-":
                        total += 1
                        data[total]=data[total].split(" ")
                        day_i=int(data[total][0])
                        weather_i=int(data[total][1])

                        print(day_i, weather_i )

                        im = Image.open(e.path)
                        #im.show()
                        day, weather = weather_detection(im)

                        if day_i==0:
                            night=night+1

                        if day_i==day:
                            if day==1:
                                w_day+=1
                            else:
                                w_night+=1


                        if weather_i == 1:
                            fog += 1
                        elif weather_i == 2:
                            rain += 1
                        elif weather_i == 3:
                            snow += 1
                        elif weather_i == 4:
                            sand += 1
                        else:
                            clean+=1

                        if weather == weather_i:
                            if weather_i == 1:
                                w_fog += 1
                            elif weather_i == 2:
                                w_rain += 1
                            elif weather_i == 3:
                                w_snow += 1
                            elif weather_i == 4:
                                w_sand += 1
                            else:
                                w_clean += 1
                        else:
                            if weather == 1:
                                g_fog += 1
                            elif weather == 2:
                                g_rain += 1
                            elif weather == 3:
                                g_snow += 1
                            elif weather == 4:
                                g_sand += 1
                            else:
                                g_clean += 1

                        # if weather != weather_i:
                        #     im.show()
                        #     print(f"{weather_i}: {weather}")
                        #
                        #     image = im.resize((1280, 1280))
                        #
                        #     img_HSV = image.convert('HSV')
                        #     arr_hsv = np.array(img_HSV)
                        #
                        #     img_gray = image.convert('L')
                        #     histogram = img_gray.histogram()
                        #     arr_gray = np.array(img_gray)
                        #
                        #     dayp = day_night(arr_hsv[:, :, 2])
                        #     fogp= fog_detection(histogram)
                        #     rainp = rain_detection(img_gray)
                        #     snowp = snow_detection(arr_hsv)
                        #     sandp = snd_detection(arr_hsv)
                        #
                        #     print(f"{total} {dayp} {fogp} {rainp} {snowp} {sandp}")
                        #     input("Press Enter to continue...")
                        #     im.close()

                        im.close()
                except(Exception) as e:
                    print(e)
    print(f"day={w_day / (total-night) * 100}")
    print(f"night={w_night / night * 100}")
    print(f"rain={w_rain / rain * 100}")
    print(f"snow={w_snow / snow * 100}")
    print(f"fog={w_fog / fog * 100}")
    print(f"sand={w_sand / sand * 100}")
    print(f"clean={w_clean / clean * 100}")
    print(f"total={(w_clean + w_rain + w_fog + w_snow + w_sand) / total * 100}")
    print("____________________________________")
    print(f"gresit rain={g_rain}")
    print(f"gresit snow={g_snow}")
    print(f"gresit fog={g_fog}")
    print(f"gresit sand={g_sand}")
    print(f"gresit clean={g_clean}")
    print(f"gresit total={(g_clean + g_rain + g_fog + g_snow + g_sand) / total * 100}")
    file.close()


def rain_removal(img):
    gray_img = img.convert('L')

    gray = np.array(gray_img, dtype=np.float32)

    blur = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32)

    noise = gray - blur

    vert_diff = np.abs(gray[1:, :] - gray[:-1, :])
    vert_diff = np.vstack([vert_diff, np.zeros((1, gray.shape[1]))])

    rain_mask = (noise > 15) & (vert_diff > 15)

    struct = np.ones((3, 3), dtype=bool)
    rain_mask_dilated = scipy.ndimage.binary_dilation(rain_mask, structure=struct)
    mask_img = Image.fromarray((rain_mask_dilated * 255).astype(np.uint8), mode='L')

    median_filtered = img.filter(ImageFilter.MedianFilter(size=9))

    derained_base = Image.composite(median_filtered, img, mask_img)

    out = fog_enhancing(derained_base)
    out = brighten(out)

    return out

def get_dark_channel(img, patch_size=15):
    r, g, b = img.split()
    min_rgb = ImageChops.darker(ImageChops.darker(r, g), b)

    if patch_size % 2 == 0:
        patch_size += 1

    return min_rgb.filter(ImageFilter.MinFilter(size=patch_size))

def fog_enhancing(img, patch_size=15, omega=0.95):
    img = img.convert("RGB")
    width, height = img.size
    pixels = list(img.getdata())

    dc_img = get_dark_channel(img, patch_size)
    dc_pixels = list(dc_img.getdata())

    num_pixels = max(int(width * height * 0.001), 1)

    sorted_indices = sorted(range(len(dc_pixels)), key=lambda i: dc_pixels[i])
    top_indices = sorted_indices[-num_pixels:]

    sum_r, sum_g, sum_b = 0, 0, 0
    for i in top_indices:
        r, g, b = pixels[i]
        sum_r += r
        sum_g += g
        sum_b += b

    A = (sum_r / num_pixels, sum_g / num_pixels, sum_b / num_pixels)

    norm_pixels = [
        (min(255, int(255 * (r / max(A[0], 1)))),
         min(255, int(255 * (g / max(A[1], 1)))),
         min(255, int(255 * (b / max(A[2], 1)))))
        for r, g, b in pixels
    ]
    norm_img = Image.new("RGB", img.size)
    norm_img.putdata(norm_pixels)

    norm_dc = get_dark_channel(norm_img, patch_size)

    t_values = [1.0 - omega * (val / 255.0) for val in norm_dc.getdata()]

    t_img = Image.new("L", img.size)
    t_img.putdata([int(t * 255) for t in t_values])

    t_img = t_img.filter(ImageFilter.GaussianBlur(radius=patch_size * 2))

    t_values = [val / 255.0 for val in t_img.getdata()]

    t0 = 0.5
    recovered_pixels = []

    for i in range(len(pixels)):
        r, g, b = pixels[i]
        t = max(t_values[i], t0)

        new_r = int(max(min((r - A[0]) / t + A[0], 255), 0))
        new_g = int(max(min((g - A[1]) / t + A[1], 255), 0))
        new_b = int(max(min((b - A[2]) / t + A[2], 255), 0))

        recovered_pixels.append((new_r, new_g, new_b))

    final_img = Image.new("RGB", img.size)
    final_img.putdata(recovered_pixels)

    return final_img

def brighten(img, gamma=1.8):
    img = img.convert("RGB")

    inv_gamma = 1.0 / gamma

    table = [int(((i / 255.0) ** inv_gamma) * 255) for i in range(256)]
    table = table * 3

    brightened_img = img.point(table)

    return brightened_img

def remove_yellow(img):
    arr=np.array(img, dtype=np.float32)

    mean_r = np.mean(arr[:,:,0])
    mean_g = np.mean(arr[:, :, 1])
    mean_b = np.mean(arr[:, :, 2])

    mean=(mean_r+mean_g+mean_b)/3

    arr[:, :, 0] = arr[:, :, 0] * (mean / max(mean_r, 1))
    arr[:, :, 1] = arr[:, :, 1] * (mean / max(mean_g, 1))
    arr[:, :, 2] = arr[:, :, 2] * (mean / max(mean_b, 1))

    arr = np.clip(arr, 0, 255).astype(np.uint8)

    return Image.fromarray(arr)

def snow_removal(img, flake_size=5, threshold=25):
    img = img.convert("RGB")
    rgb = np.asarray(img)
    saturation = np.asarray(img.convert("HSV"))[:, :, 1]

    tophat = scipy.ndimage.white_tophat(rgb.max(axis=2), size=flake_size)
    mask = (tophat > threshold) & (saturation < 80)
    mask = scipy.ndimage.binary_dilation(mask, structure=np.ones((3, 3)))

    size = flake_size + 4
    filled = scipy.ndimage.median_filter(rgb, size=(size, size, 1))
    return Image.fromarray(np.where(mask[..., None], filled, rgb))


def enhance(img):
    day, weather = weather_detection(img)

    image = img.resize((1280, 1280))

    if day==0:
        img=brighten(img)

    if weather==1:
        out=fog_enhancing(img)
        out=brighten(out)
    elif weather==2:
        out=rain_removal(img)
    elif weather==4:
        out=remove_yellow(img)
        out=fog_enhancing(out)
        out = brighten(out)
    elif weather==3:
        out=snow_removal(img)
        out = fog_enhancing(out)
    else:
        out=img

    return out

if "__main__" == __name__:
    img=Image.open("../images/preprocesare/test/images.jpeg")

    fin=enhance(img)

    img.show()
    fin.show()

    #test()
