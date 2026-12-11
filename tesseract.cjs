const { createWorker, PSM } = require('tesseract.js');
const english = require('@tesseract.js-data/eng');

async function recognize() {
  if (process.argv[2] === '--version') {
    console.log('Tesseract.js ' + require('tesseract.js/package.json').version + ' (WASM, English)');
    return;
  }
  const worker = await createWorker('eng', 1, {
    langPath: english.langPath,
    gzip: english.gzip,
    cacheMethod: 'none'
  });
  try {
    await worker.setParameters({ tessedit_pageseg_mode: PSM.AUTO });
    const { data } = await worker.recognize(process.argv[2]);
    process.stdout.write(data.text);
  } finally {
    await worker.terminate();
  }
}

recognize().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
