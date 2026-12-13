/**
 * Minimal Server-Sent Events reader for fetch() bodies.
 * Handles \r\n framing, comment/keepalive lines, multi-line data fields and a
 * trailing event that is not terminated by a blank line.
 */
export async function* readSseData(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<string, void, void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const extract = (frame: string): string | null => {
    const data: string[] = [];
    for (const line of frame.split("\n")) {
      if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
    }
    return data.length > 0 ? data.join("\n") : null;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
      let sep = buffer.indexOf("\n\n");
      while (sep !== -1) {
        const payload = extract(buffer.slice(0, sep));
        buffer = buffer.slice(sep + 2);
        if (payload !== null) yield payload;
        sep = buffer.indexOf("\n\n");
      }
    }
    buffer += decoder.decode().replace(/\r\n?/g, "\n");
    const tail = extract(buffer);
    if (tail !== null) yield tail;
  } finally {
    reader.releaseLock();
  }
}
