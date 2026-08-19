import os
import torch

from flask import (
    Flask,
    render_template,
    send_from_directory
)

from flask_wtf import FlaskForm
from flask_bootstrap import Bootstrap
from werkzeug.utils import secure_filename

from wtforms import FileField, SubmitField, FloatField, HiddenField
from wtforms.validators import Optional

from PIL import Image
from torchvision import transforms

from utils.model import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


# ============================================================
# FLASK CONFIGURATION
# ============================================================

app = Flask(__name__)

app.config["SECRET_KEY"] = "supersecretkey"

app.config["UPLOAD_FOLDER"] = "static/uploads"

app.config["ALLOWED_EXTENSIONS"] = {
    "png",
    "jpg",
    "jpeg"
}

Bootstrap(app)

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# ============================================================
# UPLOAD FORM
# ============================================================

class UploadForm(FlaskForm):

    content = FileField(
        "Content Image",
        validators=[Optional()]
    )

    style = FileField(
        "Style Image",
        validators=[Optional()]
    )

    content_path = HiddenField()

    style_path = HiddenField()

    alpha = FloatField(
        "Alpha",
        default=1.0,
        validators=[Optional()]
    )

    # IMPORTANT:
    # This must be "submit", not "sumbit_field"
    # if your HTML uses {{ form.submit() }}
    submit = SubmitField("Transfer Style")


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("========================================")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU: None - running on CPU")

print("========================================")


# ============================================================
# LOAD MODELS
# ============================================================

encoder = VGGEncoder(
    "vgg_normalised.pth"
).to(device)

decoder = Decoder().to(device)


decoder_path = (
    "C:/Users/Lenovo/OneDrive/Desktop/NST/"
    "experiment/trial3/decoder_final.pth"
)

decoder.load_state_dict(
    torch.load(
        decoder_path,
        map_location=device
    )
)


encoder.eval()
decoder.eval()


print("Models loaded successfully.")


# ============================================================
# CHECK FILE EXTENSION
# ============================================================

def allowed_file(filename):

    return (
        "." in filename
        and
        filename.rsplit(".", 1)[1].lower()
        in app.config["ALLOWED_EXTENSIONS"]
    )


# ============================================================
# STYLE TRANSFER
# ============================================================

def style_transfer(
    content_image,
    style_image,
    encoder,
    decoder,
    alpha,
    device
):

    content_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    style_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor()
    ])

    # Content image
    content_tensor = content_transform(
        content_image
    ).unsqueeze(0).to(device)

    # Style image
    style_tensor = style_transform(
        style_image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        # Encode content
        content_feats = encoder(
            content_tensor,
            is_test = True
           
        )

        # Encode style
        style_feats = encoder(
            style_tensor,
            is_test = True
            
        )

        # AdaIN
        stylized_feats = adaptive_instance_normalization(
            content_feats,
            style_feats
        )

        # Alpha blending
        stylized_feats = (
            alpha * stylized_feats
            +
            (1 - alpha) * content_feats
        )

        # Decode
        stylized_image = decoder(
            stylized_feats
        )

        return stylized_image


# ============================================================
# SAVE GENERATED IMAGE
# ============================================================

def save_image(image, path):

    image = image.cpu().clone()

    image = image.squeeze(0)

    image = image.clamp(0, 1)

    image = transforms.ToPILImage()(image)

    image.save(path)


# ============================================================
# MAIN ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def index():

    form = UploadForm()

    result_filename = None
    content_filename = None
    style_filename = None
    error = None

    # --------------------------------------------------------
    # FORM SUBMITTED
    # --------------------------------------------------------

    if form.validate_on_submit():

        # ====================================================
        # CONTENT IMAGE
        # ====================================================

        if (
            form.content.data
            and form.content.data.filename
        ):

            if allowed_file(
                form.content.data.filename
            ):

                content_filename = secure_filename(
                    form.content.data.filename
                )

                content_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    content_filename
                )

                form.content.data.save(
                    content_path
                )

                form.content_path.data = content_path

            else:

                error = "Invalid content image format."

        else:

            content_path = form.content_path.data

            if content_path:

                content_filename = os.path.basename(
                    content_path
                )


        # ====================================================
        # STYLE IMAGE
        # ====================================================

        if (
            form.style.data
            and form.style.data.filename
        ):

            if allowed_file(
                form.style.data.filename
            ):

                style_filename = secure_filename(
                    form.style.data.filename
                )

                style_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    style_filename
                )

                form.style.data.save(
                    style_path
                )

                # IMPORTANT:
                # style_path, NOT content_path
                form.style_path.data = style_path

            else:

                error = "Invalid style image format."

        else:

            style_path = form.style_path.data

            if style_path:

                style_filename = os.path.basename(
                    style_path
                )


        # ====================================================
        # RUN STYLE TRANSFER
        # ====================================================

        if (
            content_filename
            and style_filename
            and not error
        ):

            content_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                content_filename
            )

            style_path = os.path.join(
                app.config["UPLOAD_FOLDER"],
                style_filename
            )

            try:

                # Load images
                content_image = Image.open(
                    content_path
                ).convert("RGB")

                style_image = Image.open(
                    style_path
                ).convert("RGB")


                # Get alpha
                alpha = (
                    float(form.alpha.data)
                    if form.alpha.data is not None
                    else 1.0
                )


                # Keep alpha between 0 and 1
                alpha = max(
                    0.0,
                    min(1.0, alpha)
                )


                print("Starting style transfer...")

                # Run NST
                stylized_image = style_transfer(
                    content_image,
                    style_image,
                    encoder,
                    decoder,
                    alpha,
                    device
                )


                # Output filename
                result_filename = (
                    "stylized_"
                    + content_filename
                )


                result_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    result_filename
                )


                # Save result
                save_image(
                    stylized_image,
                    result_path
                )


                print(
                    "Style transfer completed:",
                    result_path
                )


            except Exception as e:

                error = str(e)

                print(
                    "Style transfer error:",
                    error
                )


    # ========================================================
    # RENDER PAGE
    # ========================================================

    return render_template(
        "index.html",
        form=form,
        result_image=result_filename,
        content_image=content_filename,
        style_image=style_filename,
        error=error
    )


# ============================================================
# SERVE UPLOADED IMAGES
# ============================================================

@app.route("/uploads/<filename>")
def send_image(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ============================================================
# SERVE EXAMPLE IMAGES
# ============================================================

@app.route("/examples/<path:filename>")
def send_example(filename):
    return send_from_directory(EXAMPLES_FOLDER, filename)


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )