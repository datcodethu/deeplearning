// Các nút điều khiển mặc định của trình phát Gradio 5.49.
(() => {
  const translations = new Map([
    ["Drop Audio Here", "Thả tệp âm thanh vào đây"],
    ["Drop an audio file here to upload", "Thả tệp âm thanh vào đây để tải lên"],
    ["Drop Video Here", "Thả tệp video vào đây"],
    ["Drop a video file here to upload", "Thả tệp video vào đây để tải lên"],
    ["Drop File Here", "Thả tệp vào đây"],
    ["Drop Files Here", "Thả các tệp vào đây"],
    ["Drop a file here to upload", "Thả tệp vào đây để tải lên"],
    ["Click to Upload", "Bấm để chọn tệp"],
    ["Click to upload", "Bấm để chọn tệp"],
    ["- or -", "hoặc"],
    ["or", "hoặc"],
    ["Upload file", "Tải tệp lên"],
    ["Upload", "Tải lên"],
    ["Record audio", "Ghi âm"],
    ["Record", "Bắt đầu ghi"],
    ["Start Recording", "Bắt đầu ghi"],
    ["Start recording", "Bắt đầu ghi"],
    ["Stop Recording", "Dừng ghi"],
    ["Stop recording", "Dừng ghi"],
    ["Stop", "Dừng"],
    ["Pause", "Tạm dừng"],
    ["pause", "Tạm dừng"],
    ["Resume", "Tiếp tục"],
    ["Play", "Phát"],
    ["Adjust volume", "Chỉnh âm lượng"],
    ["Select input device", "Chọn thiết bị thu âm"],
    ["No microphone found", "Không tìm thấy micrô"],
    ["Please allow microphone access.", "Hãy cấp quyền sử dụng micrô."],
    ["Reset audio", "Đặt lại âm thanh"],
    ["Trim audio to selection", "Cắt theo vùng đã chọn"],
    ["Reset to default value", "Khôi phục giá trị mặc định"],
    ["Remove this file", "Gỡ tệp này"],
    ["Clear", "Xóa"],
    ["Download", "Tải xuống"],
    ["Close", "Đóng"],
    ["Settings", "Cài đặt"],
    ["Built with Gradio", "Xây dựng bằng Gradio"],
    ["dog-and-rain.wav", "Mẫu tiếng chó sủa và tiếng mưa"],
    ["Examples", "Mẫu thử"],
    ["File name", "Tên tệp"],
    ["File size", "Dung lượng"],
    ["Uploading", "Đang tải lên"],
    ["Uploading...", "Đang tải lên…"],
    ["Processing...", "Đang xử lý…"],
    ["Loading...", "Đang tải…"],
    ["Waiting", "Đang chờ"],
    ["Pending", "Đang chờ"],
    ["Error", "Lỗi"],
    ["Connection errored out.", "Mất kết nối với ứng dụng."],
  ]);
  const attributes = ["aria-label", "title", "placeholder", "alt"];

  function translate(value) {
    const original = value.trim();
    const replacement = translations.get(original);
    if (replacement) return value.replace(original, replacement);
    return value
      .replace(/^Adjust playback speed to /, "Chỉnh tốc độ phát thành ")
      .replace(/^Skip backwards by /, "Tua lùi ")
      .replace(/^Skip forward by /, "Tua tới ");
  }

  function localize(node) {
    if (node.nodeType === Node.TEXT_NODE) {
      if (node.parentElement?.closest("script, style, textarea")) return;
      const translated = translate(node.data);
      if (translated !== node.data) node.data = translated;
    } else if (node.nodeType === Node.ELEMENT_NODE) {
      for (const attribute of attributes) {
        const original = node.getAttribute(attribute);
        if (original === null) continue;
        const translated = translate(original);
        if (translated !== original) node.setAttribute(attribute, translated);
      }
    }
  }

  function subtree(node) {
    localize(node);
    if (node.nodeType !== Node.ELEMENT_NODE) return;
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
    while (walker.nextNode()) localize(walker.currentNode);
  }

  function start() {
    document.documentElement.lang = "vi";
    const root = document.querySelector("gradio-app") || document.body;
    subtree(root);
    new MutationObserver((mutations) => {
      for (const mutation of mutations) {
        if (mutation.type === "childList") mutation.addedNodes.forEach(subtree);
        else localize(mutation.target);
      }
    }).observe(root, { subtree: true, childList: true, characterData: true,
                       attributes: true, attributeFilter: attributes });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
