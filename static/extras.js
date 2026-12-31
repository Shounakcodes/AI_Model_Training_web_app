// Add-on: loading indicator and per-run log blocks.
// It only watches what app.js writes; remove its two lines in index.html to switch it off.
(() => {
    const source = document.getElementById('serverResponse');
    const pill = document.getElementById('statusPill');

    const view = document.createElement('div');
    view.className = 'log runlog';
    source.after(view);
    source.hidden = true;          // app.js still writes here, we show our own copy

    const loader = document.createElement('div');
    loader.className = 'loader';
    loader.setAttribute('role', 'status');
    loader.hidden = true;
    loader.innerHTML = '<div class="loader-bar"></div><p></p>';
    view.parentElement.append(loader);

    let run = null;                // block for the current run
    let notice = null;             // messages that are not part of a run
    let runCount = 0;
    let lastStatus = pill.textContent;

    function addBlock(className) {
        const block = document.createElement('section');
        block.className = className;
        view.append(block);
        return block;
    }

    function sync() {
        const status = pill.textContent;
        let target;

        if (status === 'Uploading' && lastStatus !== 'Uploading') {
            run = addBlock('run');
            run.dataset.title = `Run ${++runCount}`;
        }
        lastStatus = status;

        if (status === 'Missing files' || !run) {
            notice = notice || addBlock('notice');
            target = notice;
        } else {
            target = run;
        }
        if (notice && target !== notice) {
            notice.remove();
            notice = null;
        }

        // show the loader from the click until the first epoch is reported
        const waiting = pill.dataset.state === 'running' && !/^Epoch \d+\//m.test(source.textContent);
        loader.hidden = !waiting;
        loader.querySelector('p').textContent = status === 'Uploading'
            ? 'Uploading your data. Please keep this page open.'
            : 'Training has started. The first result appears after epoch 1, which can take a while.';

        // scroll only when the text changes, so polling doesn't pull you away from an older run
        if (target.textContent !== source.textContent) {
            target.textContent = source.textContent;
            const spare = Math.max(0, view.clientHeight - target.offsetHeight);
            view.scrollTop = spare
                ? target.offsetTop - spare / 2                                   // fits: centre it
                : target.offsetTop + target.offsetHeight - view.clientHeight;    // tall: show newest lines
        }
    }

    const observer = new MutationObserver(sync);
    const options = { childList: true, characterData: true, subtree: true, attributes: true };
    observer.observe(source, options);
    observer.observe(pill, options);
    sync();
})();
