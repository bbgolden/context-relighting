from vendor.DanbooRegion.tricks import *
from vendor.DanbooRegion.ai import *
from skimage import graph

def go_flipped_vector(x):
    a = go_vector(x)
    b = np.fliplr(go_vector(np.fliplr(x)))
    c = np.flipud(go_vector(np.flipud(x)))
    d = np.flipud(np.fliplr(go_vector(np.flipud(np.fliplr(x)))))
    return (a + b + c + d) / 4.0

def go_transposed_vector(x):
    a = go_flipped_vector(x)
    b = np.transpose(go_flipped_vector(np.transpose(x, [1, 0, 2])), [1, 0, 2])
    return (a + b) / 2.0

def get_fill(image):
    labeled_array, num_features = label(image / 255)
    filled_area = find_all(labeled_array)
    return filled_area

def up_fill(fills, cur_fill_map):
    new_fillmap = cur_fill_map.copy()
    padded_fillmap = np.pad(cur_fill_map, [[1, 1], [1, 1]], 'constant', constant_values=0)
    max_id = np.max(cur_fill_map)
    for item in fills:
        points0 = padded_fillmap[(item[0] + 1, item[1] + 0)]
        points1 = padded_fillmap[(item[0] + 1, item[1] + 2)]
        points2 = padded_fillmap[(item[0] + 0, item[1] + 1)]
        points3 = padded_fillmap[(item[0] + 2, item[1] + 1)]
        all_points = np.concatenate([points0, points1, points2, points3], axis=0)
        pointsets, pointcounts = np.unique(all_points[all_points > 0], return_counts=True)
        if len(pointsets) == 1 and item[0].shape[0] < 128:
            new_fillmap[item] = pointsets[0]
        else:
            max_id += 1
            new_fillmap[item] = max_id
    return new_fillmap

def weight_boundary(rag, src, dst, n):
    default = {"weight": 0, "count": 0}

    count_src = rag[src].get(n, default)["count"]
    count_dst = rag[dst].get(n, default)["count"]
    weight_src = rag[src].get(n, default)["weight"]
    weight_dst = rag[dst].get(n, default)["weight"]
    
    count = count_src + count_dst
    return {
        "weight": (count_src * weight_src + count_dst * weight_dst) / count,
        "count": count}

def merge_boundary(rag, src, dst):
    pass

def apply_boundary_fraction_bias(rag, strength=0.5, confidence_gate=180):
    """
    Collapse likely subregions into a blob with their superregions. Targets shading effects
    and coloration differences.

    Shrinks weights for region-region boundaries based on how much of their perimeters they 
    share with their larger neighbors. A higher proportion of shared perimeter increases the 
    bias strength.

    Ignores region-region boundaries that already have demonstrable confidence to preserve
    intentional subregions, like mouths.
    """
    node_perimeter = {
        n: sum(data["count"] for _, _, data in rag.edges(n, data=True)) for n in rag.nodes}

    for u, v, data in rag.edges(data=True):
        if(data["weight"] > confidence_gate):
            continue # the network is already confident that this is a real boundary
        smaller = min(node_perimeter[u], node_perimeter[v])
        shared_fraction = data["count"] / smaller if smaller > 0 else 0.0
        # weights shrink more as shared_fractions tends to ~1
        data["weight"] *= 1.0 - strength * shared_fraction

def compute_region_orientations(gray_image, labels):
    # x, y gradients at each pixel: steep when perpendicular to a strand
    gx = cv2.Sobel(gray_image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_image, cv2.CV_32F, 0, 1, ksize=3)

    # smoothed structure tensor components
    # calculates a locally coherent directional signal to avoid per-pixel noise
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 2.0)
    Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 2.0)
    Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 2.0)

    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) # per-pixel orientation
    coherence = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-6)

    orientations, aspect_ratios, coherences, widths = {}, {}, {}, {}
    for region_id in np.unique(labels):
        if region_id == 0:
            continue
        mask = labels == region_id
        w = coherence[mask]
        t = theta[mask]

        # circular mean: orientation wraps around at 180 instead of 360.
        # avoid cancelling out orientations that are 180 degrees apart (which are the same in
        # this case, not opposite).
        mean_x = np.sum(w * np.cos(2 * t))
        mean_y = np.sum(w * np.sin(2 * t))
        orientations[region_id] = 0.5 * np.arctan2(mean_y, mean_x)
        coherences[region_id] = np.mean(w)  # how trustworthy this region's orientation actually is

        ys, xs = np.where(mask)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        (_, _), (rw, rh), _ = cv2.minAreaRect(pts)
        # compute region "width" to exclude small sliver regions that interfere with merging.
        widths[region_id] = min(rw, rh)
        # compute aspect ratio of the smallest rotated rectangle enclosing each region's pixels.
        # later threshold assertion ensures that bias is only applied to elongated strands.
        aspect_ratios[region_id] = max(rw, rh) / (widths[region_id] + 1e-6)

    return orientations, aspect_ratios, coherences, widths

def apply_orientation_bias(rag, orientations, aspect_ratios, coherences, widths,
                            aspect_thresh=2.5, coherence_thresh=0.3, min_width=6,
                            angle_thresh=0.35, min_agreeing_neighbors=2, strength=0.4):
    """
    Collapse adjacent strand-like regions into a larger directional blob. Targets 
    voluminous and flowing objects like hair.

    Shrinks weights for region-region boundaries based on their alignment to a common
    orientation vector.

    Ignores region-region boundaries that are isolated to avoid overmerging straight-line
    structures.
    """
    def is_strand_like(n):
        return (aspect_ratios.get(n, 0) >= aspect_thresh # rejects unelongated shapes
            and coherences.get(n, 0) >= coherence_thresh # rejects low-confidence orientations
            and widths.get(n, 0) >= min_width) # rejects thin boundary slivers

    def angle_diff(a, b):
        d = abs(a - b)
        return min(d, np.pi - d)

    visited_edges = set()
    for u in list(rag.nodes):
        if not is_strand_like(u):
            continue
        agreeing_neighbors = [
            v for v in rag[u]
            if is_strand_like(v) and angle_diff(orientations[u], orientations[v]) < angle_thresh
        ]
        if len(agreeing_neighbors) < min_agreeing_neighbors:
            continue
        for v in agreeing_neighbors:
            edge_key = frozenset((u, v))
            if edge_key in visited_edges:
                continue # an isolated elongated region: likely a highlight, not part of a strand cluster
            visited_edges.add(edge_key)
            rag[u][v]['weight'] *= 1.0 - strength

def segment(image):
    raw_img = go_srcnn(min_resize(image, 512)).clip(0, 255).astype(np.uint8)
    img_2048 = min_resize(raw_img, 2048)

    height = d_resize(go_transposed_vector(mk_resize(raw_img, 64)), img_2048.shape) * 255.0
    final_height = height.copy()
    height += (height - cv2.GaussianBlur(height, (0, 0), 3.0)) * 10.0
    height = height.clip(0, 255).astype(np.uint8)
    marker = height.copy()
    marker[marker > 135] = 255
    marker[marker < 255] = 0

    fills = get_fill(marker / 255)
    for fill in fills:
        if fill[0].shape[0] < 64:
            marker[fill] = 0
    filter = np.array([
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0]],
        dtype=np.uint8)
    big_marker = cv2.erode(marker, filter, iterations=5)
    fills = get_fill(big_marker / 255)
    for fill in fills:
        if fill[0].shape[0] < 64:
            big_marker[fill] = 0
    big_marker = cv2.dilate(big_marker, filter, iterations=5)
    small_marker = marker.copy()
    small_marker[big_marker > 127] = 0
    fin_labels, nil = label(big_marker / 255)
    fin_labels = up_fill(get_fill(small_marker), fin_labels)

    # smooth edges with bilateral filter to improve watershed results
    img_2048_smoothed = cv2.bilateralFilter(
        img_2048.clip(0, 255).astype(np.uint8), 
        d=9,
        sigmaColor=75,
        sigmaSpace=75)
    water = cv2.watershed(img_2048_smoothed, fin_labels.astype(np.int32)) + 1
    water = thinning(water)

    # final_height maps high weight to high confidence. 
    # merge_hierarchichal merges low weight edges first, so we invert the confidence.
    edge_map = 255.0 - final_height
    rag = graph.rag_boundary(water, edge_map)
    apply_boundary_fraction_bias(
        rag, 
        strength=0.50)

    gray = cv2.cvtColor(img_2048.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    orientations, aspect_ratios, coherences, widths = compute_region_orientations(gray, water)
    apply_orientation_bias(
        rag, 
        orientations, 
        aspect_ratios,
        coherences,
        widths)

    # merge all regions with the newly biased weights
    water = graph.merge_hierarchical(
        water, rag, 
        thresh=120,
        rag_copy=False,
        in_place_merge=True,
        merge_func=merge_boundary,
        weight_func=weight_boundary)
    all_region_indices = find_all(water)

    regions = np.zeros_like(img_2048, dtype=np.uint8)
    for region_indices in all_region_indices:
        regions[region_indices] = np.random.randint(low=0, high=255, size=(3,)).clip(0, 255).astype(np.uint8)

    result = np.zeros_like(img_2048, dtype=np.uint8)
    for region_indices in all_region_indices:
        result[region_indices] = np.median(img_2048[region_indices], axis=0)

    return final_height.clip(0, 255).astype(np.uint8), regions.clip(0, 255).astype(np.uint8), result.clip(0, 255).astype(np.uint8)


if __name__=='__main__':
    import sys
    image = cv2.imread(sys.argv[1])
    skeleton, region, flatten = segment(image)
    cv2.imwrite('./current_skeleton.png', skeleton)
    cv2.imwrite('./current_region.png', region)
    cv2.imwrite('./current_flatten.png', flatten)
    print('./current_skeleton.png')
    print('./current_region.png')
    print('./current_flatten.png')
    print('ok!')
