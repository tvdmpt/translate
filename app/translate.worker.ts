import { env, pipeline } from '@huggingface/transformers';

env.allowRemoteModels = true;
env.useBrowserCache = true;

type Translator = (text: string, options: Record<string, unknown>) => Promise<Array<{ translation_text?: string }>>;
let translatorPromise: Promise<Translator> | null = null;

async function getTranslator(onProgress: (progress: number) => void): Promise<Translator> {
  if (!translatorPromise) {
    translatorPromise = pipeline('translation', 'huggingworld/nllb-200-distilled-600M', {
      dtype: 'q4',
      progress_callback: (event: { status?: string; progress?: number; file?: string }) => {
        if (event.status === 'progress' && typeof event.progress === 'number') onProgress(event.progress);
        else if (event.status === 'downloading') postMessage({ type: 'status', message: `Скачивается ${event.file || 'файл модели'}…` });
        else if (event.status === 'loading') postMessage({ type: 'status', message: 'Загрузка модели в память устройства…' });
      },
    }) as Promise<Translator>;
  }
  return translatorPromise;
}

self.onmessage = async (event: MessageEvent) => {
  if (event.data?.type !== 'translate') return;
  const { text, direction } = event.data as { text: string; direction: 'ru-ba' | 'ba-ru' };
  try {
    postMessage({ type: 'status', message: 'Подготовка локальной модели…' });
    const translator = await getTranslator((progress) => postMessage({ type: 'progress', progress }));
    const result = await translator(text.slice(0, 1200), {
      src_lang: direction === 'ru-ba' ? 'rus_Cyrl' : 'bak_Cyrl',
      tgt_lang: direction === 'ru-ba' ? 'bak_Cyrl' : 'rus_Cyrl',
      max_new_tokens: 256,
      num_beams: 2,
    });
    const translation = result?.[0]?.translation_text?.trim();
    if (!translation) throw new Error('Модель не вернула перевод.');
    postMessage({ type: 'result', translation });
  } catch (error) {
    translatorPromise = null;
    postMessage({ type: 'error', message: error instanceof Error ? error.message : 'Не удалось выполнить локальный перевод.' });
  }
};
