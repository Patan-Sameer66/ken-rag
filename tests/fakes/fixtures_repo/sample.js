// Sample config-loading module used as a golden fixture for code chunking tests.

const DEFAULT_CONFIG_PATH = "config.json";

function parseConfig(raw) {
  return JSON.parse(raw);
}

class ConfigLoader {
  constructor(path = DEFAULT_CONFIG_PATH) {
    this.path = path;
  }

  load() {
    return parseConfig(readFileSync(this.path, "utf-8"));
  }

  save(data) {
    writeFileSync(this.path, JSON.stringify(data));
  }
}
