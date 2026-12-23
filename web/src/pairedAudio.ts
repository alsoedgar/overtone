// Only store files explicitly chosen for reuse. Spotify playback never enters
// this database. IndexedDB is scoped to this browser and studio origin.
export async function pairedAudio(url: string, change?: File | null): Promise<File | undefined> {
  const db = await new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open('overtone-paired-audio', 1);
    request.onupgradeneeded = () => request.result.createObjectStore('files');
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  try {
    return await new Promise<File | undefined>((resolve, reject) => {
      const tx = db.transaction('files', change === undefined ? 'readonly' : 'readwrite');
      const store = tx.objectStore('files');
      const request = change === undefined ? store.get(url)
        : change === null ? store.delete(url) : store.put(change, url);
      tx.oncomplete = () => resolve(request.result instanceof File ? request.result : undefined);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}
