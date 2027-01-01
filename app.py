import os, torch,cv2, threading
import json, uuid
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
from werkzeug.utils import secure_filename
from torchvision.io import decode_image
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
import torch.nn.functional as F
import torch.optim as optim
import torch.nn as nn


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB
app.config["MAX_FORM_PARTS"] = 25000  # max files + fields in one upload

transform= v2.ToDtype(torch.float32, scale=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

stop_events = {}   # job_id -> threading.Event

class Stopped(Exception):
    """Raised inside the training thread when a stop was requested."""

def check_stop(job_id):
    if stop_events[job_id].is_set():
        raise Stopped

def save_progress(job_id, progress):
    path = os.path.join("runs", job_id, "progress.json")
    with open(path + ".tmp", "w") as f:
        json.dump(progress, f)
    os.replace(path + ".tmp", path)   # swap in one step, so a half-written file is never read

def run_job(job_id, progress, *train_args):
    try:
        model_training(job_id, progress, *train_args)
        progress["status"] = "done"
    except Stopped:
        progress["status"] = "stopped"
    except Exception as e:
        progress["status"] = "error"
        progress["error"] = str(e)
        app.logger.exception("Training failed")
    save_progress(job_id, progress)
    stop_events.pop(job_id, None)   # the job is over, so drop its flag

# F losses expect different inputs, so each entry prepares its own
def one_hot(y, out):
    return F.one_hot(y, out.shape[1]).float()

LOSSES = {
    'cross_entropy': F.cross_entropy,
    'nll_loss': lambda out, y: F.nll_loss(F.log_softmax(out, dim=1), y),
    'binary_cross_entropy_with_logits': lambda out, y: F.binary_cross_entropy_with_logits(out, one_hot(y, out)),
    'mse_loss': lambda out, y: F.mse_loss(out.softmax(dim=1), one_hot(y, out)),
    'l1_loss': lambda out, y: F.l1_loss(out.softmax(dim=1), one_hot(y, out)),
}

# Adam takes bigger effective steps than SGD, so it gets a smaller learning rate
OPTIMIZERS = {
    'sgd': lambda params: optim.SGD(params, lr=1e-3, momentum=0.9),
    'adam': lambda params: optim.Adam(params, lr=1e-4),
    'adamw': lambda params: optim.AdamW(params, lr=1e-4),
}

def class_adjustment(model, name, classes):
    if name.startswith('resnet'):
    # resnet
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, classes)

    if name.startswith('densenet'):
    # densenet
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, classes)

    if name.startswith('convnext'):
        # convnext
        num_ftrs= model.classifier[-1].in_features
        model.classifier[-1]= nn.Linear(num_ftrs,classes)

    return model


@app.route("/progress/<job_id>")
def get_progress(job_id):
    path = os.path.join("runs", secure_filename(job_id), "progress.json")
    if not os.path.exists(path):
        return jsonify({"error": "Unknown job"}), 404
    with open(path) as f:
        return jsonify(json.load(f))

@app.route("/stop/<job_id>", methods=["POST"])
def stop_job(job_id):
    event = stop_events.get(job_id)
    if event is None:
        return jsonify({"error": "No running job with this ID"}), 404
    event.set()
    return jsonify({"status": "stopping"}), 202

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/img_pairup", methods=["POST"])
def image_pairup():
    img_list, img_name_list=[],[]
    image_files = request.files.getlist("images")
    annotation_file = request.files.get("annotation_list")
    epochs, model, opt, loss, classes= request.form['epochs'], request.form['model'], request.form['optimizer'], request.form['loss'], request.form['classes']


    if not image_files:
        return jsonify({"error": "No images were received."}), 400
    if annotation_file is None or not annotation_file.filename:
        return jsonify({"error": "No annotation CSV was received."}), 400


    image_dir = "images"
    os.makedirs(image_dir, exist_ok=True)

    for i in image_files:
        img=np.frombuffer(i.read(), dtype=np.uint8)
        img = cv2.imdecode(img, cv2.IMREAD_COLOR)
        img= np.transpose(img,(2,0,1))
        img= transform(torch.from_numpy(img))
        img_list.append(img)
        img_name_list.append(i.filename)

    df = pd.read_csv(annotation_file)


    if df.empty:
        return jsonify({"error": "The annotation CSV contains no rows."}), 400

    if len(np.unique(df[df.columns[-1]])) != int(classes):
        return jsonify({'error': 'Number of labels dont match classes'}), 400

    indices = np.random.permutation(len(df))
    train_end = int(0.7 * len(df))
    val_end = int(0.9 * len(df))
    datasets = {"train": [], "validation": [], "test": []}
    image_column, label_column= df.columns

    for split_name, split_indices in (
        ("train", indices[:train_end]),
        ("validation", indices[train_end:val_end]),
        ("test", indices[val_end:])
    ):
        for idx in split_indices:
            filename = os.path.basename(str(df.iloc[idx][image_column]))
            if filename not in img_name_list:
                continue
            img= img_list[img_name_list.index(filename)]
            datasets[split_name].append([img, int(df.iloc[idx][label_column])])

    datasets= {name: DataLoader(data, batch_size=64)
               for name, data in (('train', datasets['train']), ('val', datasets['validation']), ('test', datasets['test']))}
    job_id = uuid.uuid4().hex
    stop_events[job_id] = threading.Event()
    os.makedirs(os.path.join("runs", job_id), exist_ok=True)
    progress = {"status": "running", "epochs": int(epochs), "model": model, "loss_func": loss, "history": []}
    save_progress(job_id, progress)
    thread= threading.Thread(target=run_job, args=(job_id, progress, int(epochs), datasets, model, loss, opt, classes))
    thread.start()

    return jsonify({'status':'Loaded',
                    'job_id':job_id,
                    'images_received':len(img_name_list),
                    'annotations_received':len(df),
                    'train_length':len(datasets['train'].dataset),
                    'validation_length':len(datasets['val'].dataset),
                    'test_length':len(datasets['test'].dataset)})


def model_training(job_id, progress, epochs, datasets, model_name, loss_func, opt, classes):

    train_data, val_data= datasets['train'], datasets['val']
    model = getattr(models, model_name)(weights='IMAGENET1K_V1')
    model= class_adjustment(model, model_name, int(classes))   # form values arrive as text
    loss_func = LOSSES[loss_func]
    opt = OPTIMIZERS[opt](model.parameters())
    model= model.to(device)

    print('starting training')

    for i in range(epochs):

        # Training
        model.train()
        train_loss = 0.0
        train_accuracy=0

        for x, y in train_data:
            check_stop(job_id)
            x,y=x.to(device), y.to(device)

            y_out = model(x)
            loss = loss_func(y_out, y)

            loss.backward()
            opt.step()
            opt.zero_grad()

            train_loss += loss.item() * len(y) / len(train_data.dataset)
            train_accuracy+= (y_out.argmax(dim=1)==y).sum().item()
        train_accuracy= train_accuracy/max(len(train_data.dataset), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        val_accuracy=0

        with torch.no_grad():
            for x, y in val_data:
                check_stop(job_id)
                x,y=x.to(device), y.to(device)
                y_out = model(x)
                loss = loss_func(y_out, y)

                val_loss += loss.item() * len(y) / max(len(val_data.dataset), 1)
                val_accuracy+= (y_out.argmax(dim=1)==y).sum().item()
        val_accuracy= val_accuracy/max(len(val_data.dataset), 1)
    
        print(f"Epoch {i+1}/{epochs}")
        print("Train loss:", train_loss, ' ', 'Train accuracy:', train_accuracy)
        print("Validation loss:", val_loss, ' ', 'Validation accuracy', val_accuracy)
        print('**********')

        torch.save(
            model.state_dict(),
            os.path.join("runs", job_id, "model_weights.pth")
        )

        progress["history"].append({"epoch": i+1, "train_loss": train_loss, "train_acc": train_accuracy,
                                    "val_loss": val_loss, "val_acc": val_accuracy})
        save_progress(job_id, progress)

    return {
        "train_loss": train_loss,
        "val_loss": val_loss
    }







if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3000, debug=True)