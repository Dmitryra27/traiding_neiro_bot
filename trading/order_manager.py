from pybit.unified_trading import HTTP

class OrderManager:
    def __init__(self, session, symbol, config):
        self.session = session
        self.symbol = symbol
        self.config = config

    def place_limit_order(self, side, qty, price):
        offset = self.config['order_offset']
        adjusted_price = price * (1 + offset) if side == 'Buy' else price * (1 - offset)
        res = self.session.place_order(
            category="linear",
            symbol=self.symbol,
            side=side,
            order_type="Limit",
            qty=str(qty),
            price=str(adjusted_price),
            time_in_force="GTC"
        )
        return res
