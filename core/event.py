from typing import List, Callable, Dict

from pygame.event import Event


class UserEvent:
    type: int = -1010


class EventHandler:
    __handlers: Dict[int, List[Callable]] = dict()

    def __new__(cls, *args):
        return cls

    @classmethod
    def call(cls, event: Event, *args, **kwargs) -> None:
        for callback in cls.__handlers.get(event.type, []):
            callback(event, *args, **kwargs)

    @classmethod
    def set(cls, event: int) -> Callable:
        def outer(func: Callable):
            if not (callbacks := cls.__handlers.get(event, [])):
                cls.__handlers[event] = callbacks
            callbacks.append(func)
            return func
        return outer
