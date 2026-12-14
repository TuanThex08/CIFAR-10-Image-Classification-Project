import base64
import csv
import html
import io
import os
import sys
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from src.config import config
from src.model import resnet18, SimpleCNN
from src.utils import get_device

# Order must match the CIFAR-10 label indices used in training.
CLASSES = [
    ('plane', 'Máy bay'),
    ('car', 'Ô tô'),
    ('bird', 'Chim'),
    ('cat', 'Mèo'),
    ('deer', 'Hươu'),
    ('dog', 'Chó'),
    ('frog', 'Ếch'),
    ('horse', 'Ngựa'),
    ('ship', 'Tàu thủy'),
    ('truck', 'Xe tải'),
]
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2023, 0.1994, 0.2010)
MODEL_PATH = config.MODEL_DIR / 'best_model.pt'
SAMPLES_DIR = Path(ROOT_DIR) / 'dataset_samples'
LOW_CONFIDENCE = 0.5
MAX_IMAGES = 50      # gioi han moi lan tai len: server t3.micro chi co 1 GB RAM
BATCH_SIZE = 32      # so anh dua vao model trong 1 lan chay
GRID_COLUMNS = 3
SAMPLE_COLUMNS = 5   # so cot cua luoi chon anh mau


# ---------------------------------------------------------------- Model
@st.cache_resource
def load_trained_model():
    """Return (model, arch_name, device, error_message)."""
    if not MODEL_PATH.exists():
        return None, None, None, (
            f'Không tìm thấy file model `{MODEL_PATH.relative_to(ROOT_DIR)}`. '
            'Hãy huấn luyện trước bằng `python main.py train` '
            'hoặc đặt file model vào thư mục `models/`.'
        )

    state_dict = torch.load(MODEL_PATH, map_location='cpu')
    errors = []
    # The checkpoint may come from either architecture: try ResNet-18 first.
    for name, build in (('ResNet-18', resnet18), ('SimpleCNN', SimpleCNN)):
        model = build(num_classes=config.NUM_CLASSES)
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            errors.append(f'{name}: {str(e).splitlines()[0]}')
            continue
        device = get_device()
        model.to(device).eval()
        return model, name, device, None

    return None, None, None, (
        f'File `{MODEL_PATH.name}` tồn tại nhưng không khớp kiến trúc nào '
        '(ResNet-18, SimpleCNN).\n\n' + '\n\n'.join(f'- {e}' for e in errors)
    )


def model_input_image(image: Image.Image) -> Image.Image:
    """Resize the short side to 32 then center-crop, so the image is not distorted."""
    return transforms.Compose([
        transforms.Resize(config.IMAGE_SIZE),
        transforms.CenterCrop(config.IMAGE_SIZE),
    ])(image)


TO_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
])


def predict(model, device, image: Image.Image):
    return predict_batch(model, device, [image])[0]


def predict_batch(model, device, images, batch_size: int = BATCH_SIZE):
    """Predict many images with one forward pass per chunk.

    Returns one ranked list [(class_idx, prob), ...] per image, best class first.
    Chunks keep memory bounded on a small CPU server.
    """
    results = []
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        x = torch.stack([TO_TENSOR(model_input_image(im)) for im in chunk]).to(device)
        with torch.no_grad():
            probs = F.softmax(model(x), dim=1).cpu().numpy()
        for p in probs:
            order = p.argsort()[::-1]
            results.append([(int(i), float(p[i])) for i in order])
    return results


# ---------------------------------------------------------------- UI helpers
CSS = """
<style>
.block-container { padding-top: 2.5rem; max-width: 960px; }
.hero h1 { margin-bottom: .2rem; }
.hero p { opacity: .75; margin-top: 0; }
.result-card {
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
    background: linear-gradient(135deg, rgba(99,102,241,.14), rgba(236,72,153,.10));
    border: 1px solid rgba(99,102,241,.30);
    margin-bottom: 1.2rem;
}
.result-card .label { font-size: .85rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em; }
.result-card .name { font-size: 2rem; font-weight: 700; line-height: 1.3; }
.result-card .conf { font-size: 1.05rem; opacity: .85; }
.bar-row { display: flex; align-items: center; gap: .6rem; margin: .32rem 0; font-size: .92rem; }
.bar-row .cls { width: 7.5rem; white-space: nowrap; }
.bar-row .track { flex: 1; height: .6rem; border-radius: 99px; background: rgba(128,128,128,.18); overflow: hidden; }
.bar-row .fill { height: 100%; border-radius: 99px; background: rgba(128,128,128,.55); }
.bar-row.top .fill { background: linear-gradient(90deg, #6366f1, #ec4899); }
.bar-row.top .cls { font-weight: 600; }
.bar-row .pct { width: 3.6rem; text-align: right; font-variant-numeric: tabular-nums; opacity: .8; }
.img-box { margin: 0 0 1rem 0; text-align: center; }
.img-box img { border-radius: 12px; display: block; margin: 0 auto; max-width: 100%; height: auto; }
.img-box.full img { width: 100%; }
.img-box.small img { width: 192px; }
.img-box.thumb { margin-bottom: .2rem; }
.img-box.thumb img { width: 88px; border-radius: 8px; }
.img-pair { display: flex; gap: .5rem; margin: 0 0 1rem 0; }
.img-pair figure { flex: 1; margin: 0; text-align: center; }
.img-pair img { width: 100%; border-radius: 10px; display: block; }
.img-pair figcaption { font-size: .75rem; opacity: .6; margin-top: .25rem; }
.img-box figcaption { font-size: .85rem; opacity: .6; margin-top: .4rem; }
.mini-card {
    border-radius: 12px; padding: .55rem .75rem; margin: -.4rem 0 .3rem 0;
    background: linear-gradient(135deg, rgba(99,102,241,.14), rgba(236,72,153,.10));
    border: 1px solid rgba(99,102,241,.30);
}
.mini-card.low { background: rgba(245,158,11,.12); border-color: rgba(245,158,11,.45); }
.mini-card .name { font-size: 1.1rem; font-weight: 700; }
.mini-card .conf { font-size: .85rem; opacity: .8; }
.mini-card .file { font-size: .75rem; opacity: .6; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.class-chips span {
    display: inline-block; margin: .15rem .2rem; padding: .15rem .55rem;
    border-radius: 99px; background: rgba(128,128,128,.14); font-size: .85rem;
}
</style>
"""


def result_card(idx: int, prob: float) -> str:
    _, vi = CLASSES[idx]
    return (
        '<div class="result-card">'
        '<div class="label">Kết quả dự đoán</div>'
        f'<div class="name">{vi}</div>'
        f'<div class="conf">Độ tin cậy: <b>{prob * 100:.1f}%</b></div>'
        '</div>'
    )


def mini_card(name: str, idx: int, prob: float) -> str:
    _, vi = CLASSES[idx]
    low = ' low' if prob < LOW_CONFIDENCE else ''
    warn = ' ⚠️' if low else ''
    return (
        f'<div class="mini-card{low}">'
        f'<div class="name">{vi}</div>'
        f'<div class="conf">Độ tin cậy: <b>{prob * 100:.1f}%</b>{warn}</div>'
        f'<div class="file" title="{html.escape(name)}">{html.escape(name)}</div>'
        '</div>'
    )


def results_csv(names, ranked_list) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(['file', 'predicted_class', 'predicted_class_vi', 'confidence']
                    + [en for en, _ in CLASSES])
    for name, ranked in zip(names, ranked_list):
        idx, prob = ranked[0]
        by_class = dict(ranked)
        writer.writerow([name, CLASSES[idx][0], CLASSES[idx][1], f'{prob:.4f}']
                        + [f'{by_class[i]:.4f}' for i in range(len(CLASSES))])
    # utf-8-sig: Excel mo dung tieng Viet
    return buf.getvalue().encode('utf-8-sig')


def prob_bars(ranked) -> str:
    rows = []
    for rank, (idx, prob) in enumerate(ranked):
        _, vi = CLASSES[idx]
        rows.append(
            f'<div class="bar-row{" top" if rank == 0 else ""}">'
            f'<span class="cls">{vi}</span>'
            f'<span class="track"><span class="fill" style="display:block;width:{prob * 100:.1f}%"></span></span>'
            f'<span class="pct">{prob * 100:.1f}%</span>'
            '</div>'
        )
    return ''.join(rows)


IMAGE_TARGETS = {'full': 480, 'small': 192, 'thumb': 88}


def image_uri(image: Image.Image, target: int) -> str:
    """PNG data URI, scaled so the longest side is about `target` px."""
    w, h = image.size
    scale = target / max(w, h)
    if scale > 1:
        # Upscale tiny images (e.g. 32x32 CIFAR) with sharp pixels instead of browser blur.
        image = image.resize((round(w * scale), round(h * scale)), Image.NEAREST)
    else:
        image = image.copy()
        image.thumbnail((target, target))  # keep the websocket payload small
    buf = io.BytesIO()
    image.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def show_image(image: Image.Image, caption: str = '', size: str = 'full'):
    """Embed the image as base64 instead of st.image.

    st.image serves files from /media, which returns HTTP 500 with Streamlit 1.57 +
    Starlette 1.x (Streamlit's gzip middleware never sends the response start for
    image/jpeg and image/png). Inline data URIs avoid that endpoint entirely.
    size: 'full' fills the column, 'small' is 192px, 'thumb' is 88px.
    """
    cap = f'<figcaption>{html.escape(caption)}</figcaption>' if caption else ''
    st.markdown(
        f'<figure class="img-box {size}"><img src="{image_uri(image, IMAGE_TARGETS[size])}">{cap}</figure>',
        unsafe_allow_html=True,
    )


def show_image_pair(image: Image.Image):
    """Original next to what the model actually receives (32x32 after resize + crop)."""
    s = config.IMAGE_SIZE
    figs = [
        (image_uri(image, 160), 'Ảnh gốc'),
        (image_uri(model_input_image(image), 160), f'Model nhìn thấy ({s}×{s})'),
    ]
    st.markdown(
        '<div class="img-pair">'
        + ''.join(f'<figure><img src="{u}"><figcaption>{c}</figcaption></figure>' for u, c in figs)
        + '</div>',
        unsafe_allow_html=True,
    )


def set_samples(names, value: bool):
    """Callback of the sample form buttons: tick / untick every sample at once."""
    for name in names:
        st.session_state[f'sample_{name}'] = value


def clear_uploads():
    """Callback: a new key gives an empty file_uploader (Streamlit has no reset API)."""
    st.session_state.upload_gen = st.session_state.get('upload_gen', 0) + 1


def open_image(source):
    try:
        return Image.open(source).convert('RGB')
    except (UnidentifiedImageError, OSError):
        return None


# ---------------------------------------------------------------- Page
st.set_page_config(page_title='Phân loại ảnh CIFAR-10', page_icon='📷', layout='centered')
st.markdown(CSS, unsafe_allow_html=True)

model, arch_name, device, load_error = load_trained_model()

with st.sidebar:
    st.header('📖 Hướng dẫn')
    st.markdown(
        f'1. Tải ảnh lên (PNG / JPG, tối đa {MAX_IMAGES} ảnh): chọn nhiều file cùng lúc '
        '(Ctrl+A trong hộp chọn file) hoặc chọn **cả thư mục**, rồi bấm **Phân loại**.\n'
        '2. Ảnh mẫu: tích chọn (hoặc **Chọn tất cả**) rồi bấm **Phân loại** — '
        'mọi ảnh được xử lý cùng lúc.\n'
        '3. Ảnh tải lên và ảnh mẫu được gộp chung vào một lần dự đoán.\n'
        '4. Bật **Hiện ảnh model nhìn thấy** để xem ảnh 32×32 mà model nhận, '
        'áp dụng cho tất cả ảnh.\n'
        '5. Nhiều ảnh: xem bảng tóm tắt và tải kết quả về file CSV.'
    )
    st.subheader('Các lớp nhận diện được')
    st.markdown(
        '<div class="class-chips">'
        + ''.join(f'<span>{vi}</span>' for _, vi in CLASSES)
        + '</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        'Model chỉ biết 10 lớp trên. Ảnh thuộc loại khác (người, đồ ăn…) '
        'vẫn sẽ bị xếp vào một trong 10 lớp này.'
    )
    st.subheader('Thông tin model')
    if model is not None:
        st.markdown(
            f'- Kiến trúc: **{arch_name}**\n'
            f'- Thiết bị: **{device.type.upper()}**\n'
            f'- Kích thước đầu vào: **{config.IMAGE_SIZE}×{config.IMAGE_SIZE}**'
        )
    else:
        st.markdown('- Chưa load được model')

st.markdown(
    '<div class="hero"><h1>📷 Phân loại ảnh CIFAR-10</h1>'
    '<p>Tải ảnh lên để mạng CNN dự đoán ảnh thuộc lớp nào trong 10 lớp CIFAR-10.</p></div>',
    unsafe_allow_html=True,
)

if load_error:
    st.error(load_error)
    st.stop()

tab_upload, tab_sample = st.tabs(['⬆️ Tải ảnh lên', '🖼️ Ảnh mẫu'])
images, names = [], []   # anh doc duoc va ten file tuong ung

with tab_upload:
    mode = st.radio(
        'Cách chọn', ['🗂️ Nhiều file', '📁 Cả thư mục'], horizontal=True,
        label_visibility='collapsed',
        help='Nhiều file: trong hộp chọn file bấm Ctrl+A hoặc giữ Ctrl/Shift để chọn nhiều ảnh. '
             'Cả thư mục: lấy mọi ảnh PNG/JPG trong thư mục và các thư mục con.',
    )
    by_folder = mode.endswith('thư mục')
    gen = st.session_state.get('upload_gen', 0)
    # Form: files chosen in the dialog are only classified when a button is
    # pressed, all together in one batch.
    with st.form('upload_form', border=False):
        uploaded = st.file_uploader(
            'Chọn ảnh', type=['png', 'jpg', 'jpeg'],
            accept_multiple_files='directory' if by_folder else True,
            key=f'upload_{"dir" if by_folder else "files"}_{gen}',
            label_visibility='collapsed',
        ) or []
        u1, u2 = st.columns(2)
        u1.form_submit_button('🔍 Phân loại', type='primary', width='stretch')
        u2.form_submit_button('✖️ Xóa ảnh đã tải', width='stretch', on_click=clear_uploads)
    if len(uploaded) > MAX_IMAGES:
        st.warning(f'Chỉ xử lý {MAX_IMAGES} ảnh đầu tiên (đã chọn {len(uploaded)} ảnh).')
        uploaded = uploaded[:MAX_IMAGES]
    bad = []
    for f in uploaded:
        im = open_image(f)
        if im is None:
            bad.append(f.name)
        else:
            images.append(im)
            names.append(f.name)
    if bad:
        st.error('Không đọc được các file sau, đã bỏ qua: ' + ', '.join(bad))

with tab_sample:
    samples = sorted(SAMPLES_DIR.glob('*.png')) if SAMPLES_DIR.exists() else []
    if samples:
        sample_names = [p.name for p in samples]
        sample_images = {p.name: open_image(p) for p in samples}
        # Form: ticking boxes does not rerun the app; every ticked image is
        # classified together when a button is pressed.
        with st.form('sample_form', border=False):
            st.caption('Tích chọn ảnh mẫu từ tập test rồi bấm **Phân loại** để xử lý tất cả cùng lúc.')
            for row_start in range(0, len(samples), SAMPLE_COLUMNS):
                cols = st.columns(SAMPLE_COLUMNS)
                for col, name in zip(cols, sample_names[row_start:row_start + SAMPLE_COLUMNS]):
                    with col:
                        if sample_images[name] is not None:
                            show_image(sample_images[name], size='thumb')
                        st.checkbox(Path(name).stem.removeprefix('sample_'), key=f'sample_{name}')
            b1, b2, b3 = st.columns(3)
            b1.form_submit_button('🔍 Phân loại', type='primary', width='stretch')
            b2.form_submit_button('☑️ Chọn tất cả', width='stretch',
                                  on_click=set_samples, args=(sample_names, True))
            b3.form_submit_button('✖️ Bỏ chọn', width='stretch',
                                  on_click=set_samples, args=(sample_names, False))
        for name in sample_names:
            if st.session_state.get(f'sample_{name}') and sample_images[name] is not None:
                images.append(sample_images[name])
                names.append(name)
    else:
        st.caption('Chưa có ảnh mẫu. Chạy `python export_dataset_samples.py` để tạo.')

if len(images) > MAX_IMAGES:
    st.warning(f'Chỉ xử lý {MAX_IMAGES} ảnh đầu tiên (đã chọn {len(images)} ảnh).')
    images, names = images[:MAX_IMAGES], names[:MAX_IMAGES]

if not images:
    st.info('👆 Tải ảnh lên hoặc chọn ảnh mẫu để bắt đầu.')
    st.stop()

ranked_list = predict_batch(model, device, images)

# Display switches apply to every image at once, not one expander at a time.
opt1, opt2 = st.columns(2)
show_model_view = opt1.toggle(
    f' Hiện ảnh model nhìn thấy ({config.IMAGE_SIZE}×{config.IMAGE_SIZE})',
    help='Ảnh được thu nhỏ cạnh ngắn về 32 px rồi cắt phần giữa, nên chi tiết nhỏ sẽ mất.',
)
show_all_probs = opt2.toggle(' Hiện xác suất 10 lớp cho mọi ảnh') if len(images) > 1 else False

# ---------------------------------------------------------------- Nhieu anh
if len(images) > 1:
    n_low = sum(r[0][1] < LOW_CONFIDENCE for r in ranked_list)
    counts = {}
    for r in ranked_list:
        counts[r[0][0]] = counts.get(r[0][0], 0) + 1

    st.subheader(f'Kết quả cho {len(images)} ảnh')
    m1, m2, m3 = st.columns(3)
    m1.metric('Số ảnh', len(images))
    m2.metric('Số lớp xuất hiện', len(counts))
    m3.metric('Độ tin cậy thấp', n_low)
    st.markdown(
        '<div class="class-chips">'
        + ''.join(
            f'<span>{CLASSES[i][1]}: <b>{c}</b></span>'
            for i, c in sorted(counts.items(), key=lambda kv: -kv[1])
        )
        + '</div>',
        unsafe_allow_html=True,
    )

    st.download_button(
        '⬇️ Tải kết quả (CSV)', data=results_csv(names, ranked_list),
        file_name='ket_qua_phan_loai.csv', mime='text/csv',
    )

    with st.expander('Bảng tóm tắt', expanded=False):
        st.dataframe(
            [
                {
                    'Ảnh': name,
                    'Dự đoán': CLASSES[r[0][0]][1],
                    'Độ tin cậy (%)': round(r[0][1] * 100, 1),
                    'Lớp thứ 2': f'{CLASSES[r[1][0]][1]} ({r[1][1] * 100:.1f}%)',
                }
                for name, r in zip(names, ranked_list)
            ],
            hide_index=True, width='stretch',
        )

    for row_start in range(0, len(images), GRID_COLUMNS):
        cols = st.columns(GRID_COLUMNS, gap='medium')
        for col, im, name, ranked in zip(
            cols, images[row_start:row_start + GRID_COLUMNS],
            names[row_start:row_start + GRID_COLUMNS],
            ranked_list[row_start:row_start + GRID_COLUMNS],
        ):
            with col:
                if show_model_view:
                    show_image_pair(im)
                else:
                    show_image(im, size='small')
                st.markdown(mini_card(name, *ranked[0]), unsafe_allow_html=True)
                if show_all_probs:
                    st.markdown(prob_bars(ranked), unsafe_allow_html=True)
                else:
                    with st.expander('Xác suất các lớp'):
                        st.markdown(prob_bars(ranked), unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------------------- Mot anh
image, source_name, ranked = images[0], names[0], ranked_list[0]
top_idx, top_prob = ranked[0]

col_img, col_res = st.columns([1, 1.15], gap='large')

with col_img:
    show_image(image, caption=source_name)
    if show_model_view:
        show_image(model_input_image(image), size='small',
                   caption=f'Model nhìn thấy ({config.IMAGE_SIZE}×{config.IMAGE_SIZE})')
        st.caption('Ảnh được thu nhỏ cạnh ngắn rồi cắt phần giữa, nên chi tiết nhỏ sẽ mất.')

with col_res:
    st.markdown(result_card(top_idx, top_prob), unsafe_allow_html=True)
    if top_prob < LOW_CONFIDENCE:
        st.warning(
            'Độ tin cậy thấp: ảnh có thể không thuộc 10 lớp CIFAR-10, '
            'hoặc vật thể quá nhỏ / không rõ.'
        )
    st.markdown('**Xác suất các lớp**')
    st.markdown(prob_bars(ranked), unsafe_allow_html=True)
