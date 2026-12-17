import tkinter as tk
from tkinter import ttk
import json, threading, queue
from src.desktop.client import ApiClient


class Window(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Binance   /   Часовые свечи")
        self.configure(bg="#eef3f6", padx=22, pady=18)
        self.client = ApiClient()
        self.q = queue.Queue()
        self.fields = {}
        self.buttons = []

        def label(text, row, col, size=11):
            tk.Label(
                self,
                text=text,
                bg="#eef3f6",
                fg="#143551",
                font=("DejaVu Sans", size, "bold" if size > 12 else "normal"),
            ).grid(
                row=row,
                column=col,
                sticky="w",
                pady=4,
                columnspan=4 if size > 12 else 1,
            )

        label("Размах следующего часа", 0, 0, 18)
        for i, (name, text, v) in enumerate(
            zip(
                [
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "number_of_trades",
                    "weekday",
                    "hour",
                    "group",
                ],
                [
                    "Открытие",
                    "Максимум",
                    "Минимум",
                    "Закрытие",
                    "Объём",
                    "Сделок",
                    "День (Пн = 0)",
                    "Час UTC",
                    "Группа",
                ],
                [20000, 20200, 19900, 20100, 500, 8000, 0, 12, "Пн"],
            )
        ):
            row, col = i // 2 + 1, 2 * (i % 2)
            label(text, row, col)
            entry = ttk.Entry(self, width=17, font=("DejaVu Sans", 11))
            entry.insert(0, str(v))
            entry.grid(row=row, column=col + 1, padx=10)
            self.fields[name] = entry
        for i, text in enumerate(["Состояние", "Статистика", "Признаки", "Прогноз"]):
            b = ttk.Button(self, text=text, command=lambda j=i: self.start(j))
            b.grid(row=6, column=i, pady=12, sticky="ew")
            self.buttons.append(b)
        self.out = tk.Text(
            self,
            width=65,
            height=9,
            bg="#12344b",
            fg="#e5fffa",
            relief="flat",
            padx=14,
            pady=12,
            font=("DejaVu Sans Mono", 11),
        )
        self.out.grid(row=7, column=0, columnspan=4, sticky="ew")
        self.status = tk.StringVar(value="Готово")
        tk.Label(self, textvariable=self.status, fg="#006f6d", bg="#eef3f6").grid(
            row=8, column=0, columnspan=4, sticky="w", pady=6
        )
        self.after(50, self.poll)

    def start(self, i):
        data = {k: e.get() for k, e in self.fields.items()}
        group = data.pop("group")
        self.buttons[i]["state"] = "disabled"
        self.status.set("Запрос…")

        def task():
            try:
                r = [
                    self.client.health,
                    lambda: self.client.group_stats(group),
                    self.client.top_features,
                    lambda: self.client.predict(data),
                ][i]()
                msg = (
                    f'Прогноз на следующий час\n\n{r["prediction"]:.2f} б.п.   ·   {r["prediction"]/100:.3f} %'
                    if i == 3
                    else json.dumps(r, ensure_ascii=False, indent=2)
                )
                self.q.put((i, msg, "Получен ответ"))
            except Exception as e:
                self.q.put((i, str(e), "Ошибка"))

        threading.Thread(target=task, daemon=True).start()

    def poll(self):
        while not self.q.empty():
            i, msg, status = self.q.get()
            self.buttons[i]["state"] = "normal"
            self.out.delete("1.0", "end")
            self.out.insert("end", msg)
            self.status.set(status)
        self.after(50, self.poll)


if __name__ == "__main__":
    Window().mainloop()
