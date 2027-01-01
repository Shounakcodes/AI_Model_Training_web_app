let uploaded_images = [];
let uploaded_annots = null;
var model= null;
var epochs=null;
var lossFunc= null;
var optimizer=null;

const imageInput = document.getElementById('imageInput');
const annotInput = document.getElementById('annotInput');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const cardTitle = document.getElementById('cardTitle');
let currentJobId = null;

stopBtn.addEventListener('click', async function() {
    stopBtn.disabled = true;
    stopBtn.textContent = 'Stopping...';
    try {
        const response = await fetch(`/stop/${currentJobId}`, { method: 'POST' });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
    } catch (error) {
        console.error('Stop failed:', error);
        stopBtn.disabled = false;          // let the user try again
        stopBtn.textContent = 'Stop training';
    }
});
const statusPill = document.getElementById('statusPill');
const statusLog = document.getElementById('serverResponse');
const uploadSummary = document.getElementById('uploadSummary');
const barInner = document.getElementById('barInner');

function setStatus(state, message) {
    statusPill.dataset.state = state;
    statusPill.textContent = message;
}

imageInput.addEventListener('change', function(event) {
    uploaded_images = Array.from(event.target.files).filter(file =>
        /\.(jpg|jpeg|png|tif|tiff|bmp|webp)$/i.test(file.name)
    );

    const name = uploaded_images.length
        ? `${uploaded_images.length} images selected`
        : 'No supported images found';

    document.getElementById('imageName').textContent = name;
    document.getElementById('imageDrop').classList.toggle('has-file', uploaded_images.length > 0);
    uploadSummary.textContent = `${uploaded_images.length} images selected`;
});

annotInput.addEventListener('change', function(event) {
    uploaded_annots = event.target.files[0] || null;

    document.getElementById('annotName').textContent =
        uploaded_annots ? uploaded_annots.name : 'No file selected';

    document.getElementById('annotDrop').classList.toggle('has-file', Boolean(uploaded_annots));
});

startBtn.addEventListener('click', async function() {
    if (uploaded_images.length === 0 || !uploaded_annots) {
        setStatus('error', 'Missing files');
        statusLog.textContent = 'Please select an image folder and an annotation CSV.';
        return;
    }

    const formData = new FormData();

    uploaded_images.forEach(file => {
        formData.append('images',file, file.name);
    });
    formData.append('annotation_list', uploaded_annots, uploaded_annots.name);
    formData.append('epochs', Number(document.getElementById('epochs').value));
    formData.append('model', document.getElementById('modelName').value);
    formData.append('optimizer', document.getElementById('optimizer').value);
    formData.append('loss', document.getElementById('lossFunc').value);
    formData.append('classes', Number(document.getElementById('numClasses').value));


    startBtn.disabled = true;
    setStatus('running', 'Uploading');
    uploadSummary.textContent = `Sending ${uploaded_images.length} images`;
    statusLog.textContent = 'Uploading files to the server...';
    cardTitle.textContent = 'Upload status';   // reset for a new run
    barInner.style.width = '35%';
    try {
        const response = await fetch('/img_pairup', {
            method: 'POST',
            body: formData
        });
        console.log('done', response)
        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || `HTTP ${response.status}`);
        }

        barInner.style.width = '100%';     // upload finished
        await new Promise(resolve => setTimeout(resolve, 800));
        setStatus('running', 'Training');
        barInner.style.width = '0%';
        uploadSummary.textContent = 'Training started';
        cardTitle.textContent = 'Training progress';
        currentJobId = result.job_id;
        stopBtn.textContent = 'Stop training';
        stopBtn.disabled = false;
        stopBtn.hidden = false;

        // Show summary rather than printing potentially huge image arrays.
      statusLog.textContent = JSON.stringify({
                status: result.status,
                images_received: result.images_received,
                annotations_received: result.annotations_received,
                train_count: result.train_length || undefined,
                validation_count: result.validation_length || undefined,
                test_count: result.test_length || undefined
            }, null, 2);

        pollProgress(result.job_id, statusLog.textContent);
    } catch (error) {
        setStatus('error', 'Upload failed');
        barInner.style.width = '0%';
        statusLog.textContent = error.message;
        console.error('Upload failed:', error);
        startBtn.disabled = false;
    }
});

// Ask the server for this job's progress, then ask again in 2 s until it finishes.
async function pollProgress(jobId, summary) {
    try {
        const response = await fetch(`/progress/${jobId}`);
        const job = await response.json();
        if (!response.ok) {
            throw new Error(job.error || `HTTP ${response.status}`);
        }

        const lines = job.history.map(h =>
            `Epoch ${h.epoch}/${job.epochs}  ` +
            `train loss ${h.train_loss.toFixed(4)}  acc ${(h.train_acc * 100).toFixed(1)}%  |  ` +
            `val loss ${h.val_loss.toFixed(4)}  acc ${(h.val_acc * 100).toFixed(1)}%`
        );
        statusLog.textContent = [
            summary,
            `Job ${jobId}\nModel ${job.model}, loss ${job.loss_func}`,
            ...lines,
            job.error ? `Error: ${job.error}` : ''
        ].join('\n');
        statusLog.scrollTop = statusLog.scrollHeight;
        barInner.style.width = `${100 * job.history.length / job.epochs}%`;

        if (job.status === 'running') {
            setTimeout(() => pollProgress(jobId, summary), 2000);
            return;
        }
        const endings = { done: 'complete', stopped: 'stopped', error: 'failed' };
        const ending = endings[job.status];
        setStatus(job.status, ending[0].toUpperCase() + ending.slice(1));
        cardTitle.textContent = `Training ${ending}`;
        uploadSummary.textContent = `${job.history.length} of ${job.epochs} epochs finished`;
        stopBtn.hidden = true;
        startBtn.disabled = false;
    } catch (error) {
        // a dropped request shouldn't end the display, so try again
        console.error('Progress check failed:', error);
        setTimeout(() => pollProgress(jobId, summary), 5000);
    }
}