import torch
import torch.nn as nn


class Puck2Vec(nn.Module):
    def __init__(self, n_frames, players_frame=11, transformer_dim=512, trans_layers=3, trans_heads=8, moves=11, *args, **kwargs) -> None:  # type: ignore
        super().__init__(*args, **kwargs)
        self.n_frames = n_frames
        self.d = transformer_dim
        self.moves = moves
        self.players_frame = players_frame

        pos_dim = 4  # x, y, off, goalie
        look_dim = 6  # x + dx, y + dy, dx, dy, off, goalie
        state_dim = 2  # home skaters, away skaters

        self.position_mlp = nn.Sequential(
            nn.Linear(pos_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, transformer_dim),
        )

        self.lookahead_mlp = nn.Sequential(
            nn.Linear(look_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, transformer_dim),
        )

        self.init_mlp = nn.Sequential(
            nn.Linear(pos_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, transformer_dim),
        )

        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, transformer_dim),
        )

        self.movement_head = nn.Sequential(
            nn.Linear(transformer_dim, 256), nn.ReLU(), nn.Linear(256, self.moves**2)
        )

        self.trans = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(transformer_dim, trans_heads, batch_first=True),
            trans_layers,
        )

    def encode(self, player_x, player_y, off, goalie, player_dxs, player_dys, home_skaters, away_skaters,
               exists=None, look_exists=None):
        # goalie: float, shaped like player_x; 1 for a goalie, 0 for a skater
        # home_skaters, away_skaters: float, shaped (batch, n_frames); skaters each team should have on ice
        # exists: bool, shaped (batch, n_frames, players_frame) like player_x; False where a slot holds no player,
        #   so that slot's tokens are padding and nothing attends to them
        # look_exists: bool, same shape; False where the move to the next frame isn't one player's (defaults to exists)
        pos_token = self.position_mlp(
            torch.stack([player_x, player_y, off, goalie], -1)
        )  # one position token per player per frame
        lookahead_token = self.lookahead_mlp(
            torch.stack(
                [
                    player_x + player_dxs,
                    player_y + player_dys,
                    player_dxs,
                    player_dys,
                    off,
                    goalie,
                ],
                -1,
            )
        )  # one lookahead token per player per frame
        init_token = self.init_mlp(
            torch.stack([player_x[:, 0], player_y[:, 0], off[:, 0], goalie[:, 0]], -1)
        )  # one init token per player, from the first frame
        frame = torch.stack([pos_token, lookahead_token], 3).flatten(
            2, 3
        )  # per frame: player 1's position, player 1's lookahead, player 2's position, ...
        state_token = self.state_mlp(
            torch.stack([home_skaters, away_skaters], -1)
        )  # one state token per frame
        # players_frame init tokens, then 2 tokens per player per frame, then n_frames state tokens
        seq = torch.cat([init_token, frame.flatten(1, 2), state_token], 1)

        pad = None
        if exists is not None:
            look_exists = exists if look_exists is None else look_exists
            state_exists = torch.ones_like(exists[:, :, 0])  # state tokens are never padding
            pad = ~torch.cat([exists[:, 0], torch.stack([exists, look_exists], 3).flatten(1), state_exists], 1)
        out = self.trans(seq, src_key_padding_mask=pad)  # bidirectional: every token sees every other token
        K = self.players_frame
        return out[:, K:K + 2 * self.n_frames * K].reshape(
            -1, self.n_frames, K, 2, self.d
        )  # (batch, n_frames, players_frame, position|lookahead, transformer_dim)

    def get_rink_state(
        self, player_x, player_y, off, goalie, player_dxs, player_dys, home_skaters, away_skaters, pool="mean",
        exists=None, look_exists=None
    ):
        # every player's position token in a frame = the model's read of the board in that frame
        pos_out = self.encode(
            player_x, player_y, off, goalie, player_dxs, player_dys, home_skaters, away_skaters, exists, look_exists
        )[
            :, :, :, 0
        ]  # (batch, n_frames, players_frame, transformer_dim)
        if pool == "mean":
            return pos_out.mean(2)  # (batch, n_frames, transformer_dim)
        if pool == "concat":
            return pos_out.flatten(2, 3)  # (batch, n_frames, players_frame * transformer_dim), players in input order
        return pos_out  # (batch, n_frames, players_frame, transformer_dim)

    def forward(self, player_x, player_y, off, goalie, player_dxs, player_dys, home_skaters, away_skaters,
                exists=None, look_exists=None):
        pos_out = self.encode(
            player_x, player_y, off, goalie, player_dxs, player_dys, home_skaters, away_skaters, exists, look_exists
        )[
            :, :, :, 0
        ]
        move_logits = self.movement_head(pos_out)  # read moves off each pos_token

        return move_logits


if __name__ == "__main__":
    from torchview import draw_graph  # only needed for the diagram

    model = Puck2Vec(n_frames=10, transformer_dim=256)

    B, T, K = 8, 10, 11
    inputs = tuple(torch.randn(B, T, K) for _ in range(6)) + tuple(torch.randn(B, T) for _ in range(2))
    g = draw_graph(
        model,
        input_data=inputs,
        depth=1,
        hide_inner_tensors=True,
        roll=True,
        graph_dir="TB",
    )
    g.visual_graph.attr(label="Puck2Vec", labelloc="t", fontsize="20")
    g.visual_graph.render("model_architecture", format="png")
