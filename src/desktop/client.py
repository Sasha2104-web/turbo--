import os, httpx


class ApiError(Exception):
    pass


class ApiClient:
    def __init__(self, url=None):
        self.url = (url or os.getenv("API_URL", "http://127.0.0.1:8765")).rstrip("/")

    def request(self, path, payload=None):
        try:
            r = httpx.request(
                "GET" if payload is None else "POST",
                self.url + path,
                json=payload,
                timeout=12,
            )
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise ApiError(
                f"Нет связи с {self.url}. См. запуск сервера в README."
            ) from e
        if r.status_code == 422:
            raise ApiError("Проверьте значения полей и диапазоны цен.")
        if r.is_error:
            raise ApiError(str(r.json().get("detail", r.status_code)))
        return r.json()

    def health(self):
        return self.request("/health")

    def group_stats(self, name):
        return self.request("/groups/" + name + "/stats")

    def top_features(self, limit=5):
        return self.request("/features/top?limit=" + str(limit))

    def predict(self, data):
        return self.request("/predict", data)
