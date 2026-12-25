// Qπ text multi-turn agent with reasoning proof.
// Synthetic EN/SK dialogues: user turns, tool calls, tool results fed back,
// follow-ups referencing prior state (cheaper / tomorrow / that one / second),
// corrections, and clarification when ambiguous.
// Sequence: <user> bytes <asst> [<think>trace</think>] CALL/ASK/ANSWER
//           <tool> result bytes <user> ... <eos>
// Loss only on assistant tokens. Byte vocab + 4 specials. Pure Rust.
use crate::model::{compute_inner_dim, AdamW, KvCache, ModelConfig, PgLoss, Workspace, GPT};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::HashMap;
use std::time::Instant;

const USER: usize = 256;
const ASST: usize = 257;
const TOOL: usize = 258;
const EOS: usize = 259;
const VOCAB: usize = 260;
const EMBD: usize = 128;

#[derive(Clone, Copy, PartialEq)]
enum Mode { Train, HeldTemplate, HeldEntity }

#[derive(Clone)]
struct Turn {
    user: String,
    think: String,
    action: String,
    tool: Option<String>,
    kind: String,
}
#[derive(Clone)]
struct Dialogue {
    lang: String,
    subset: String,
    turns: Vec<Turn>,
}

fn config() -> ModelConfig {
    ModelConfig {
        vocab_size: VOCAB, n_embd: EMBD, n_head: 4, n_kv_head: 2, n_layer: 4,
        block_size: 768, n_experts: 1, top_k: 0,
        inner_dim: compute_inner_dim(EMBD, 4.0),
        use_rmsnorm_gamma: true, use_qk_norm: true, tie_weights: true,
        router_grad: false, aux_loss_weight: 0.0, z_loss_weight: 0.0,
        eps_norm: 1e-5, mlp_act: "swiglu".into(), moe_aux_free: false,
        logit_cap: 0.0, canon_k: 0, attn_gate: 0, use_embed_norm: true,
        mtp_weight: 0.0, rope_scale: 1.0, rope_interp: false,
    }
}

fn pick<'a>(rng: &mut StdRng, xs: &[&'a str]) -> &'a str { xs[rng.gen_range(0..xs.len())] }
fn tpl(rng: &mut StdRng, mode: Mode, train: &[&str], held: &[&str]) -> String {
    match mode {
        Mode::HeldTemplate => pick(rng, held).to_string(),
        _ => pick(rng, train).to_string(),
    }
}

// (canonical, en, sk nominative, sk "to X" form)
const CITIES: &[(&str, &str, &str, &str)] = &[
    ("malta", "Malta", "Malta", "Malty"),
    ("barcelona", "Barcelona", "Barcelona", "Barcelony"),
    ("rome", "Rome", "Rím", "Ríma"),
    ("paris", "Paris", "Paríž", "Paríža"),
    ("london", "London", "Londýn", "Londýna"),
    ("prague", "Prague", "Praha", "Prahy"),
    ("budapest", "Budapest", "Budapešť", "Budapešti"),
    ("athens", "Athens", "Atény", "Atén"),
    ("vienna", "Vienna", "Viedeň", "Viedne"),
];
const CITIES_HELD: &[(&str, &str, &str, &str)] = &[
    ("lisbon", "Lisbon", "Lisabon", "Lisabonu"),
    ("dublin", "Dublin", "Dublin", "Dublinu"),
    ("krakow", "Krakow", "Krakov", "Krakova"),
    ("porto", "Porto", "Porto", "Porta"),
];
// (canonical, en, sk)
const DATES: &[(&str, &str, &str)] = &[
    ("today", "today", "dnes"),
    ("tomorrow", "tomorrow", "zajtra"),
    ("friday", "on Friday", "v piatok"),
    ("saturday", "on Saturday", "v sobotu"),
    ("next_week", "next week", "budúci týždeň"),
];
const CATS: &[(&str, &str, &str)] = &[
    ("groceries", "groceries", "potraviny"),
    ("transport", "transport", "dopravu"),
    ("shopping", "shopping", "nákupy"),
    ("eating_out", "eating out", "jedlo vonku"),
    ("rent", "rent", "nájom"),
];
const PERIODS: &[(&str, &str, &str)] = &[
    ("this_week", "this week", "tento týždeň"),
    ("last_week", "last week", "minulý týždeň"),
    ("this_month", "this month", "tento mesiac"),
    ("last_month", "last month", "minulý mesiac"),
];
// (canonical, en phrase, sk phrase)
const REMINDERS: &[(&str, &str, &str)] = &[
    ("call_mom", "call mom", "zavolať mame"),
    ("buy_milk", "buy milk", "kúpiť mlieko"),
    ("pay_rent", "pay rent", "zaplatiť nájom"),
    ("dentist", "dentist", "zubára"),
    ("water_plants", "water plants", "poliať kvety"),
];
const REMINDERS_HELD: &[(&str, &str, &str)] = &[
    ("book_train", "book train", "rezervovať vlak"),
    ("renew_passport", "renew passport", "obnoviť pas"),
    ("fix_bike", "fix bike", "opraviť bicykel"),
];

fn city(rng: &mut StdRng, mode: Mode) -> (&'static str, &'static str, &'static str, &'static str) {
    let xs = if mode == Mode::HeldEntity { CITIES_HELD } else { CITIES };
    xs[rng.gen_range(0..xs.len())]
}
fn date(rng: &mut StdRng) -> (&'static str, &'static str, &'static str) {
    DATES[rng.gen_range(0..4)] // not next_week as initial (shift target)
}
fn next_date(canon: &str) -> (&'static str, &'static str, &'static str) {
    let i = DATES.iter().position(|d| d.0 == canon).unwrap();
    DATES[(i + 1).min(DATES.len() - 1)]
}
fn results(rng: &mut StdRng, prefix: char, base: i32) -> (String, Vec<(String, i32)>) {
    let mut items = Vec::new();
    let mut used = Vec::new();
    for _ in 0..3 {
        let id = format!("{prefix}{}", rng.gen_range(100..999));
        let mut price = base + rng.gen_range(-60..90);
        while used.contains(&price) { price += 7; }
        used.push(price);
        items.push((id, price));
    }
    let text = items.iter().map(|(id, p)| format!("{id}={p}")).collect::<Vec<_>>().join(" ");
    (text, items)
}
fn cheapest(items: &[(String, i32)]) -> (String, i32) {
    items.iter().min_by_key(|(_, p)| *p).unwrap().clone()
}
fn prices_think(items: &[(String, i32)]) -> String {
    items.iter().map(|(id, p)| format!("{id}={p}")).collect::<Vec<_>>().join(" ")
}

struct Ctx { sk: bool, mode: Mode }
impl Ctx {
    fn u(&self, rng: &mut StdRng, en_t: &[&str], en_h: &[&str], sk_t: &[&str], sk_h: &[&str]) -> String {
        if self.sk { tpl(rng, self.mode, sk_t, sk_h) } else { tpl(rng, self.mode, en_t, en_h) }
    }
    fn city_name(&self, c: &(&str, &str, &str, &str)) -> String {
        if self.sk { c.3.to_string() } else { c.1.to_string() }
    }
    fn city_nom(&self, c: &(&str, &str, &str, &str)) -> String {
        if self.sk { c.2.to_string() } else { c.1.to_string() }
    }
    fn date_name(&self, d: &(&str, &str, &str)) -> String {
        if self.sk { d.2.to_string() } else { d.1.to_string() }
    }
}

fn maybe_thanks(rng: &mut StdRng, ctx: &Ctx, turns: &mut Vec<Turn>) {
    if rng.gen_bool(0.3) {
        turns.push(Turn {
            user: ctx.u(rng, &["thanks", "great, thanks"], &["perfect, that is all"],
                        &["ďakujem", "super, ďakujem"], &["perfektné, to je všetko"]),
            think: "done".into(),
            action: "ANSWER(done)".into(),
            tool: None,
            kind: "thanks".into(),
        });
    }
}

fn book_turn(rng: &mut StdRng, ctx: &Ctx, items: &[(String, i32)], hotel: bool) -> Turn {
    let (tool, noun_en, noun_sk) = if hotel { ("book_hotel", "hotel", "hotel") } else { ("book_flight", "flight", "let") };
    if rng.gen_bool(0.6) {
        let (id, price) = cheapest(items);
        Turn {
            user: ctx.u(rng,
                &["book the cheapest one", "take the cheapest", &format!("book the cheapest {noun_en}")],
                &["go with the lowest price", "reserve whichever costs least"],
                &["rezervuj ten najlacnejší", "beriem najlacnejší", &format!("rezervuj najlacnejší {noun_sk}")],
                &["vyber ten s najnižšou cenou", "rezervuj, ktorý stojí najmenej"]),
            think: format!("{}; min={id} {price}", prices_think(items)),
            action: format!("CALL {tool}(id={id})"),
            tool: Some("booked".into()),
            kind: "book_cheapest".into(),
        }
    } else {
        let idx = rng.gen_range(0..3);
        let ord_en = ["first", "second", "third"][idx];
        let ord_sk = ["prvý", "druhý", "tretí"][idx];
        let id = items[idx].0.clone();
        Turn {
            user: ctx.u(rng,
                &[&format!("book the {ord_en} one"), &format!("take the {ord_en}")],
                &[&format!("reserve option number {}", idx + 1)],
                &[&format!("rezervuj {ord_sk}"), &format!("beriem {ord_sk}")],
                &[&format!("rezervuj možnosť číslo {}", idx + 1)]),
            think: format!("{}; #{}={id}", prices_think(items), idx + 1),
            action: format!("CALL {tool}(id={id})"),
            tool: Some("booked".into()),
            kind: "book_ordinal".into(),
        }
    }
}

fn flight_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let mut c = city(rng, ctx.mode);
    let mut d = date(rng);
    let mut max_price = pick(rng, &["200", "250", "300", "350", "400"]).parse::<i32>().unwrap();
    let user = ctx.u(rng,
        &[&format!("flights to {} {} under {max_price}", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("find a flight to {} {}, max {max_price} euros", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("I need to fly to {} {} for under {max_price}", ctx.city_name(&c), ctx.date_name(&d))],
        &[&format!("any cheap way to get to {} {}? budget {max_price}", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("look up airfare to {} {}, nothing over {max_price}", ctx.city_name(&c), ctx.date_name(&d))],
        &[&format!("lety do {} {} do {max_price} eur", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("nájdi let do {} {}, max {max_price} eur", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("potrebujem letieť do {} {} do {max_price}", ctx.city_name(&c), ctx.date_name(&d))],
        &[&format!("nejaký lacný spôsob ako sa dostať do {} {}? rozpočet {max_price}", ctx.city_name(&c), ctx.date_name(&d)),
          &format!("pozri letenky do {} {}, nič nad {max_price}", ctx.city_name(&c), ctx.date_name(&d))]);
    let (res, mut items) = results(rng, 'F', max_price - 40);
    let mut turns = vec![Turn {
        user,
        think: format!("to={} date={} max={max_price}", c.0, d.0),
        action: format!("CALL search_flights(to={},date={},max_price={max_price})", c.0, d.0),
        tool: Some(format!("flights {res}")),
        kind: "initial".into(),
    }];
    // 1-2 refinements / corrections
    let n_ref = if rng.gen_bool(0.5) { 1 } else { 2 };
    for _ in 0..n_ref {
        match rng.gen_range(0..4) {
            0 => { // cheaper: max = cheapest result - 20
                let (_, cp) = cheapest(&items);
                let new_max = cp - 20;
                let user = ctx.u(rng,
                    &["cheaper please", "anything cheaper?", "too expensive, cheaper"],
                    &["that is over budget, lower", "find something for less"],
                    &["lacnejšie prosím", "niečo lacnejšie?", "drahé, lacnejšie"],
                    &["to je nad rozpočet, nižšie", "nájdi niečo za menej"]);
                let (res, new_items) = results(rng, 'F', new_max - 30);
                turns.push(Turn {
                    user,
                    think: format!("keep to={} date={}; max {max_price}->{new_max}", c.0, d.0),
                    action: format!("CALL search_flights(to={},date={},max_price={new_max})", c.0, d.0),
                    tool: Some(format!("flights {res}")),
                    kind: "refine_cheaper".into(),
                });
                max_price = new_max; items = new_items;
            }
            1 => { // date shift
                let nd = next_date(d.0);
                let user = ctx.u(rng,
                    &["same but a day later", &format!("what about {} instead?", ctx.date_name(&nd)), "move it one day later"],
                    &["shift it to the next day", &format!("try {} rather", ctx.date_name(&nd))],
                    &["to isté ale o deň neskôr", &format!("a čo {}?", ctx.date_name(&nd)), "posuň to o deň"],
                    &["presuň to na ďalší deň", &format!("skús radšej {}", ctx.date_name(&nd))]);
                let (res, new_items) = results(rng, 'F', max_price - 40);
                turns.push(Turn {
                    user,
                    think: format!("keep to={} max={max_price}; date {}->{}", c.0, d.0, nd.0),
                    action: format!("CALL search_flights(to={},date={},max_price={max_price})", c.0, nd.0),
                    tool: Some(format!("flights {res}")),
                    kind: "refine_date".into(),
                });
                d = nd; items = new_items;
            }
            2 => { // correction: destination
                let mut nc = city(rng, ctx.mode);
                while nc.0 == c.0 { nc = city(rng, ctx.mode); }
                let user = ctx.u(rng,
                    &[&format!("no, to {} instead", ctx.city_name(&nc)), &format!("actually {} not {}", ctx.city_name(&nc), ctx.city_nom(&c))],
                    &[&format!("change destination to {}", ctx.city_nom(&nc)), &format!("scratch that, {} please", ctx.city_nom(&nc))],
                    &[&format!("nie, do {} namiesto toho", ctx.city_name(&nc)), &format!("vlastne {} nie {}", ctx.city_nom(&nc), ctx.city_nom(&c))],
                    &[&format!("zmeň cieľ na {}", ctx.city_nom(&nc)), &format!("zabudni na to, {} prosím", ctx.city_nom(&nc))]);
                let (res, new_items) = results(rng, 'F', max_price - 40);
                turns.push(Turn {
                    user,
                    think: format!("keep date={} max={max_price}; to {}->{}", d.0, c.0, nc.0),
                    action: format!("CALL search_flights(to={},date={},max_price={max_price})", nc.0, d.0),
                    tool: Some(format!("flights {res}")),
                    kind: "correction".into(),
                });
                c = nc; items = new_items;
            }
            _ => { // compare answer, then continue to booking below
                let (id, price) = cheapest(&items);
                let user = ctx.u(rng,
                    &["which is cheapest?", "which one costs least?"],
                    &["what is the lowest price there?"],
                    &["ktorý je najlacnejší?", "ktorý stojí najmenej?"],
                    &["aká je tam najnižšia cena?"]);
                turns.push(Turn {
                    user,
                    think: format!("{}; min={id} {price}", prices_think(&items)),
                    action: format!("ANSWER(id={id},price={price})"),
                    tool: None,
                    kind: "compare".into(),
                });
            }
        }
    }
    if rng.gen_bool(0.85) {
        turns.push(book_turn(rng, ctx, &items, false));
    }
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn hotel_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let c = city(rng, ctx.mode);
    let mut d = date(rng);
    let mut nights = rng.gen_range(1..5);
    let mut max_price = pick(rng, &["80", "100", "120", "150"]).parse::<i32>().unwrap();
    let user = ctx.u(rng,
        &[&format!("hotel in {} {} for {nights} nights under {max_price}", ctx.city_nom(&c), ctx.date_name(&d)),
          &format!("find a hotel in {} {}, {nights} nights, max {max_price} a night", ctx.city_nom(&c), ctx.date_name(&d))],
        &[&format!("somewhere to stay in {} {} for {nights} nights, budget {max_price}", ctx.city_nom(&c), ctx.date_name(&d))],
        &[&format!("hotel v meste {} {} na {nights} noci do {max_price}", ctx.city_nom(&c), ctx.date_name(&d)),
          &format!("nájdi hotel {} {}, {nights} noci, max {max_price} za noc", ctx.city_nom(&c), ctx.date_name(&d))],
        &[&format!("ubytovanie v meste {} {} na {nights} noci, rozpočet {max_price}", ctx.city_nom(&c), ctx.date_name(&d))]);
    let (res, mut items) = results(rng, 'H', max_price - 15);
    let mut turns = vec![Turn {
        user,
        think: format!("city={} date={} nights={nights} max={max_price}", c.0, d.0),
        action: format!("CALL search_hotels(city={},date={},nights={nights},max_price={max_price})", c.0, d.0),
        tool: Some(format!("hotels {res}")),
        kind: "initial".into(),
    }];
    match rng.gen_range(0..3) {
        0 => {
            let nn = nights + 1;
            let user = ctx.u(rng,
                &["one night longer", "add a night", &format!("make it {nn} nights")],
                &["extend the stay by a night"],
                &["o noc dlhšie", "pridaj noc", &format!("nech je to {nn} noci")],
                &["predĺž pobyt o noc"]);
            let (res, ni) = results(rng, 'H', max_price - 15);
            turns.push(Turn {
                user,
                think: format!("keep city={} date={} max={max_price}; nights {nights}->{nn}", c.0, d.0),
                action: format!("CALL search_hotels(city={},date={},nights={nn},max_price={max_price})", c.0, d.0),
                tool: Some(format!("hotels {res}")),
                kind: "longer".into(),
            });
            nights = nn; items = ni;
        }
        1 => {
            let (_, cp) = cheapest(&items);
            let nm = cp - 10;
            let user = ctx.u(rng,
                &["cheaper please", "anything cheaper?"],
                &["lower the budget"],
                &["lacnejšie prosím", "niečo lacnejšie?"],
                &["zníž rozpočet"]);
            let (res, ni) = results(rng, 'H', nm - 10);
            turns.push(Turn {
                user,
                think: format!("keep city={} date={} nights={nights}; max {max_price}->{nm}", c.0, d.0),
                action: format!("CALL search_hotels(city={},date={},nights={nights},max_price={nm})", c.0, d.0),
                tool: Some(format!("hotels {res}")),
                kind: "refine_cheaper".into(),
            });
            max_price = nm; items = ni;
        }
        _ => {
            let nd = next_date(d.0);
            let user = ctx.u(rng,
                &["same but a day later", &format!("what about {}?", ctx.date_name(&nd))],
                &["shift check-in a day"],
                &["to isté o deň neskôr", &format!("a čo {}?", ctx.date_name(&nd))],
                &["posuň príchod o deň"]);
            let (res, ni) = results(rng, 'H', max_price - 15);
            turns.push(Turn {
                user,
                think: format!("keep city={} nights={nights} max={max_price}; date {}->{}", c.0, d.0, nd.0),
                action: format!("CALL search_hotels(city={},date={},nights={nights},max_price={max_price})", c.0, nd.0),
                tool: Some(format!("hotels {res}")),
                kind: "refine_date".into(),
            });
            d = nd; items = ni;
        }
    }
    let _ = (nights, max_price, d);
    if rng.gen_bool(0.85) { turns.push(book_turn(rng, ctx, &items, true)); }
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn clarify_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let c = city(rng, ctx.mode);
    let d = date(rng);
    let mut turns = Vec::new();
    if rng.gen_bool(0.5) {
        // missing destination, then missing date
        turns.push(Turn {
            user: ctx.u(rng, &["book me a flight", "I want to fly somewhere"],
                        &["get me on a plane"],
                        &["rezervuj mi let", "chcem niekam letieť"],
                        &["dostaň ma do lietadla"]),
            think: "missing destination".into(),
            action: "ASK(field=destination)".into(),
            tool: None, kind: "clarify_ask".into(),
        });
        turns.push(Turn {
            user: ctx.u(rng, &[&format!("to {}", ctx.city_name(&c)), &ctx.city_nom(&c).clone()],
                        &[&format!("{} would be nice", ctx.city_nom(&c))],
                        &[&format!("do {}", ctx.city_name(&c)), &ctx.city_nom(&c).clone()],
                        &[&format!("{} by bolo fajn", ctx.city_nom(&c))]),
            think: format!("to={}; missing date", c.0),
            action: "ASK(field=date)".into(),
            tool: None, kind: "clarify_ask".into(),
        });
    } else {
        // destination given, date missing
        turns.push(Turn {
            user: ctx.u(rng, &[&format!("flights to {}", ctx.city_name(&c)), &format!("I want to fly to {}", ctx.city_name(&c))],
                        &[&format!("get me to {}", ctx.city_name(&c))],
                        &[&format!("lety do {}", ctx.city_name(&c)), &format!("chcem letieť do {}", ctx.city_name(&c))],
                        &[&format!("dostaň ma do {}", ctx.city_name(&c))]),
            think: format!("to={}; missing date", c.0),
            action: "ASK(field=date)".into(),
            tool: None, kind: "clarify_ask".into(),
        });
    }
    let (res, items) = results(rng, 'F', 220);
    turns.push(Turn {
        user: ctx.date_name(&d),
        think: format!("to={} date={}", c.0, d.0),
        action: format!("CALL search_flights(to={},date={})", c.0, d.0),
        tool: Some(format!("flights {res}")),
        kind: "clarify_fill".into(),
    });
    if rng.gen_bool(0.8) { turns.push(book_turn(rng, ctx, &items, false)); }
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn weather_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let c = city(rng, ctx.mode);
    let d = date(rng);
    let temp = rng.gen_range(2..32);
    let cond = pick(rng, &["sunny", "rain", "cloudy", "windy"]);
    let mut turns = vec![Turn {
        user: ctx.u(rng,
            &[&format!("weather in {} {}?", ctx.city_nom(&c), ctx.date_name(&d)),
              &format!("how is the weather in {} {}?", ctx.city_nom(&c), ctx.date_name(&d))],
            &[&format!("will it be nice in {} {}?", ctx.city_nom(&c), ctx.date_name(&d))],
            &[&format!("počasie {} {}?", ctx.city_nom(&c), ctx.date_name(&d)),
              &format!("aké bude počasie {} {}?", ctx.city_nom(&c), ctx.date_name(&d))],
            &[&format!("bude pekne {} {}?", ctx.city_nom(&c), ctx.date_name(&d))]),
        think: format!("city={} date={}", c.0, d.0),
        action: format!("CALL get_weather(city={},date={})", c.0, d.0),
        tool: Some(format!("temp={temp} {cond}")),
        kind: "initial".into(),
    }];
    if rng.gen_bool(0.6) {
        let max_price = pick(rng, &["200", "250", "300"]);
        let (res, items) = results(rng, 'F', 210);
        turns.push(Turn {
            user: ctx.u(rng,
                &[&format!("and flights there under {max_price}?"), &format!("flights there {} under {max_price}", ctx.date_name(&d))],
                &[&format!("how do I get there for under {max_price}?")],
                &[&format!("a lety tam do {max_price}?"), &format!("lety tam {} do {max_price}", ctx.date_name(&d))],
                &[&format!("ako sa tam dostanem do {max_price}?")]),
            think: format!("keep to={} date={}; max={max_price}", c.0, d.0),
            action: format!("CALL search_flights(to={},date={},max_price={max_price})", c.0, d.0),
            tool: Some(format!("flights {res}")),
            kind: "switch_tool".into(),
        });
        if rng.gen_bool(0.8) { turns.push(book_turn(rng, ctx, &items, false)); }
    } else {
        let nights = rng.gen_range(1..4);
        let (res, items) = results(rng, 'H', 95);
        turns.push(Turn {
            user: ctx.u(rng,
                &[&format!("and a hotel there for {nights} nights?")],
                &[&format!("where can I stay there {nights} nights?")],
                &[&format!("a hotel tam na {nights} noci?")],
                &[&format!("kde tam môžem spať {nights} noci?")]),
            think: format!("keep city={} date={}; nights={nights}", c.0, d.0),
            action: format!("CALL search_hotels(city={},date={},nights={nights})", c.0, d.0),
            tool: Some(format!("hotels {res}")),
            kind: "switch_tool".into(),
        });
        if rng.gen_bool(0.8) { turns.push(book_turn(rng, ctx, &items, true)); }
    }
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn finance_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let mut cat = CATS[rng.gen_range(0..CATS.len())];
    let mut per = PERIODS[rng.gen_range(0..PERIODS.len())];
    let cat_name = |ctx: &Ctx, c: &(&str, &str, &str)| if ctx.sk { c.2.to_string() } else { c.1.to_string() };
    let per_name = |ctx: &Ctx, p: &(&str, &str, &str)| if ctx.sk { p.2.to_string() } else { p.1.to_string() };
    let total = rng.gen_range(20..600);
    let mut turns = vec![Turn {
        user: ctx.u(rng,
            &[&format!("how much did I spend on {} {}?", cat_name(ctx, &cat), per_name(ctx, &per)),
              &format!("{} spending {}?", cat_name(ctx, &cat), per_name(ctx, &per))],
            &[&format!("what did {} cost me {}?", cat_name(ctx, &cat), per_name(ctx, &per))],
            &[&format!("koľko som minul na {} {}?", cat_name(ctx, &cat), per_name(ctx, &per)),
              &format!("výdavky na {} {}?", cat_name(ctx, &cat), per_name(ctx, &per))],
            &[&format!("čo ma stálo {} {}?", cat_name(ctx, &cat), per_name(ctx, &per))]),
        think: format!("cat={} period={}", cat.0, per.0),
        action: format!("CALL ask_spending(category={},period={})", cat.0, per.0),
        tool: Some(format!("total={total}")),
        kind: "initial".into(),
    }];
    for _ in 0..2 {
        if rng.gen_bool(0.5) {
            let mut np = PERIODS[rng.gen_range(0..PERIODS.len())];
            while np.0 == per.0 { np = PERIODS[rng.gen_range(0..PERIODS.len())]; }
            let user = ctx.u(rng,
                &[&format!("and {}?", per_name(ctx, &np)), &format!("what about {}?", per_name(ctx, &np))],
                &[&format!("same for {}", per_name(ctx, &np))],
                &[&format!("a {}?", per_name(ctx, &np)), &format!("čo {}?", per_name(ctx, &np))],
                &[&format!("to isté {}", per_name(ctx, &np))]);
            turns.push(Turn {
                user,
                think: format!("keep cat={}; period {}->{}", cat.0, per.0, np.0),
                action: format!("CALL ask_spending(category={},period={})", cat.0, np.0),
                tool: Some(format!("total={}", rng.gen_range(20..600))),
                kind: "period_change".into(),
            });
            per = np;
        } else {
            let mut nc = CATS[rng.gen_range(0..CATS.len())];
            while nc.0 == cat.0 { nc = CATS[rng.gen_range(0..CATS.len())]; }
            let user = ctx.u(rng,
                &[&format!("and {}?", cat_name(ctx, &nc)), &format!("what about {}?", cat_name(ctx, &nc))],
                &[&format!("same question for {}", cat_name(ctx, &nc))],
                &[&format!("a {}?", cat_name(ctx, &nc)), &format!("čo {}?", cat_name(ctx, &nc))],
                &[&format!("tá istá otázka na {}", cat_name(ctx, &nc))]);
            turns.push(Turn {
                user,
                think: format!("keep period={}; cat {}->{}", per.0, cat.0, nc.0),
                action: format!("CALL ask_spending(category={},period={})", nc.0, per.0),
                tool: Some(format!("total={}", rng.gen_range(20..600))),
                kind: "category_change".into(),
            });
            cat = nc;
        }
    }
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn health_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let periods: &[(&str, &str, &str)] = &[
        ("today", "today", "dnes"), ("yesterday", "yesterday", "včera"),
        ("this_week", "this week", "tento týždeň"), ("last_week", "last week", "minulý týždeň"),
    ];
    let mut per = periods[rng.gen_range(0..periods.len())];
    let per_name = |ctx: &Ctx, p: &(&str, &str, &str)| if ctx.sk { p.2.to_string() } else { p.1.to_string() };
    let mut turns = vec![Turn {
        user: ctx.u(rng,
            &[&format!("how did I sleep {}?", per_name(ctx, &per)), &format!("my sleep {}?", per_name(ctx, &per))],
            &[&format!("sleep quality {}?", per_name(ctx, &per))],
            &[&format!("ako som spal {}?", per_name(ctx, &per)), &format!("môj spánok {}?", per_name(ctx, &per))],
            &[&format!("kvalita spánku {}?", per_name(ctx, &per))]),
        think: format!("period={}", per.0),
        action: format!("CALL get_sleep(period={})", per.0),
        tool: Some(format!("score={} hours={}.{}", rng.gen_range(55..98), rng.gen_range(5..9), rng.gen_range(0..9))),
        kind: "initial".into(),
    }];
    // switch to HRV same period
    turns.push(Turn {
        user: ctx.u(rng, &["and my HRV?", "what about HRV?"], &["heart rate variability too?"],
                    &["a moje HRV?", "čo HRV?"], &["variabilita srdcového tepu tiež?"]),
        think: format!("keep period={}; tool sleep->hrv", per.0),
        action: format!("CALL get_hrv(period={})", per.0),
        tool: Some(format!("ms={}", rng.gen_range(35..95))),
        kind: "switch_tool".into(),
    });
    let mut np = periods[rng.gen_range(0..periods.len())];
    while np.0 == per.0 { np = periods[rng.gen_range(0..periods.len())]; }
    turns.push(Turn {
        user: ctx.u(rng,
            &[&format!("and {}?", per_name(ctx, &np))],
            &[&format!("same {}", per_name(ctx, &np))],
            &[&format!("a {}?", per_name(ctx, &np))],
            &[&format!("to isté {}", per_name(ctx, &np))]),
        think: format!("keep tool=hrv; period {}->{}", per.0, np.0),
        action: format!("CALL get_hrv(period={})", np.0),
        tool: Some(format!("ms={}", rng.gen_range(35..95))),
        kind: "period_change".into(),
    });
    per = np;
    let _ = per;
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

#[allow(unused_assignments)]
fn reminder_dialogue(rng: &mut StdRng, ctx: &Ctx) -> Vec<Turn> {
    let xs = if ctx.mode == Mode::HeldEntity { REMINDERS_HELD } else { REMINDERS };
    let mut rem = xs[rng.gen_range(0..xs.len())];
    let mut d = date(rng);
    let rem_name = |ctx: &Ctx, r: &(&str, &str, &str)| if ctx.sk { r.2.to_string() } else { r.1.to_string() };
    let mut turns = vec![Turn {
        user: ctx.u(rng,
            &[&format!("remind me to {} {}", rem_name(ctx, &rem), ctx.date_name(&d)),
              &format!("set a reminder: {} {}", rem_name(ctx, &rem), ctx.date_name(&d))],
            &[&format!("do not let me forget to {} {}", rem_name(ctx, &rem), ctx.date_name(&d))],
            &[&format!("pripomeň mi {} {}", rem_name(ctx, &rem), ctx.date_name(&d)),
              &format!("nastav pripomienku: {} {}", rem_name(ctx, &rem), ctx.date_name(&d))],
            &[&format!("nedovoľ mi zabudnúť {} {}", rem_name(ctx, &rem), ctx.date_name(&d))]),
        think: format!("text={} date={}", rem.0, d.0),
        action: format!("CALL set_reminder(text={},date={})", rem.0, d.0),
        tool: Some("saved".into()),
        kind: "initial".into(),
    }];
    if rng.gen_bool(0.5) {
        let nd = next_date(d.0);
        turns.push(Turn {
            user: ctx.u(rng,
                &["move it a day later", &format!("move it to {}", ctx.date_name(&nd))],
                &["push it to the next day"],
                &["posuň to o deň", &format!("presuň to {}", ctx.date_name(&nd))],
                &["odlož to na ďalší deň"]),
            think: format!("keep text={}; date {}->{}", rem.0, d.0, nd.0),
            action: format!("CALL set_reminder(text={},date={})", rem.0, nd.0),
            tool: Some("saved".into()),
            kind: "move".into(),
        });
        d = nd;
    } else {
        let mut nr = xs[rng.gen_range(0..xs.len())];
        while nr.0 == rem.0 { nr = xs[rng.gen_range(0..xs.len())]; }
        turns.push(Turn {
            user: ctx.u(rng,
                &[&format!("actually {} instead", rem_name(ctx, &nr)), &format!("change it to {}", rem_name(ctx, &nr))],
                &[&format!("make it {} rather", rem_name(ctx, &nr))],
                &[&format!("vlastne {} namiesto toho", rem_name(ctx, &nr)), &format!("zmeň to na {}", rem_name(ctx, &nr))],
                &[&format!("nech je to radšej {}", rem_name(ctx, &nr))]),
            think: format!("keep date={}; text {}->{}", d.0, rem.0, nr.0),
            action: format!("CALL set_reminder(text={},date={})", nr.0, d.0),
            tool: Some("saved".into()),
            kind: "correction".into(),
        });
        rem = nr;
    }
    let _ = rem;
    maybe_thanks(rng, ctx, &mut turns);
    turns
}

fn gen_dialogue(rng: &mut StdRng, mode: Mode) -> Dialogue {
    let ctx = Ctx { sk: rng.gen_bool(0.5), mode };
    let turns = match rng.gen_range(0..10) {
        0..=2 => flight_dialogue(rng, &ctx),
        3..=4 => hotel_dialogue(rng, &ctx),
        5 => clarify_dialogue(rng, &ctx),
        6 => weather_dialogue(rng, &ctx),
        7 => finance_dialogue(rng, &ctx),
        8 => health_dialogue(rng, &ctx),
        _ => reminder_dialogue(rng, &ctx),
    };
    Dialogue {
        lang: if ctx.sk { "sk".into() } else { "en".into() },
        subset: match mode {
            Mode::Train => "val".into(),
            Mode::HeldTemplate => "held-template".into(),
            Mode::HeldEntity => "held-entity".into(),
        },
        turns,
    }
}

// ---- tokenization / batching ----

fn assistant_text(turn: &Turn, think: bool) -> String {
    if think {
        format!("<think>{}</think>{}", turn.think, turn.action)
    } else {
        turn.action.clone()
    }
}

/// Full dialogue tokens with per-token "is assistant content" flags.
fn dialogue_tokens(d: &Dialogue, think: bool) -> (Vec<usize>, Vec<bool>) {
    let mut toks = Vec::new();
    let mut is_asst = Vec::new();
    for t in &d.turns {
        toks.push(USER); is_asst.push(false);
        for &b in t.user.as_bytes() { toks.push(b as usize); is_asst.push(false); }
        toks.push(ASST); is_asst.push(false);
        for &b in assistant_text(t, think).as_bytes() { toks.push(b as usize); is_asst.push(true); }
        toks.push(EOS); is_asst.push(true);
        if let Some(tool) = &t.tool {
            toks.push(TOOL); is_asst.push(false);
            for &b in tool.as_bytes() { toks.push(b as usize); is_asst.push(false); }
        }
    }
    (toks, is_asst)
}

/// Prompt tokens for turn `ti` (gold history) ending with ASST marker.
fn prompt_tokens(d: &Dialogue, ti: usize) -> Vec<usize> {
    let mut toks = Vec::new();
    for (i, t) in d.turns.iter().enumerate() {
        toks.push(USER);
        toks.extend(t.user.as_bytes().iter().map(|&b| b as usize));
        toks.push(ASST);
        if i == ti { break; }
        // gold assistant reply in history: always with think trace as trained
        // (eval of no-think model passes think=false via prompt_tokens_think)
        toks.extend(assistant_text(t, true).as_bytes().iter().map(|&b| b as usize));
        toks.push(EOS);
        if let Some(tool) = &t.tool {
            toks.push(TOOL);
            toks.extend(tool.as_bytes().iter().map(|&b| b as usize));
        }
    }
    toks
}
fn prompt_tokens_think(d: &Dialogue, ti: usize, think: bool) -> Vec<usize> {
    if think { return prompt_tokens(d, ti); }
    let mut toks = Vec::new();
    for (i, t) in d.turns.iter().enumerate() {
        toks.push(USER);
        toks.extend(t.user.as_bytes().iter().map(|&b| b as usize));
        toks.push(ASST);
        if i == ti { break; }
        toks.extend(assistant_text(t, false).as_bytes().iter().map(|&b| b as usize));
        toks.push(EOS);
        if let Some(tool) = &t.tool {
            toks.push(TOOL);
            toks.extend(tool.as_bytes().iter().map(|&b| b as usize));
        }
    }
    toks
}

fn extract_action(text: &str) -> String {
    let t = text.trim();
    let t = if let Some(pos) = t.rfind("</think>") { &t[pos + 8..] } else { t };
    t.trim().to_string()
}

fn greedy(model: &GPT, prompt: &[usize], ws: &mut Workspace) -> (String, bool) {
    let mut kv = KvCache::new(&model.cfg);
    let mut logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits = model.decode_step(tok, pos, &mut kv, ws).to_vec();
    }
    let mut pos = prompt.len();
    let mut out: Vec<u8> = Vec::new();
    let mut terminated = false;
    for _ in 0..140 {
        let tok = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i).unwrap();
        if tok == EOS { terminated = true; break; }
        if tok >= 256 || pos >= model.cfg.block_size { break; }
        out.push(tok as u8);
        logits = model.decode_step(tok, pos, &mut kv, ws).to_vec();
        pos += 1;
    }
    (String::from_utf8_lossy(&out).trim().to_string(), terminated)
}

struct EvalOut { turn_exact: f32, dialogue_success: f32 }
fn evaluate(model: &GPT, data: &[Dialogue], think: bool, label: &str, show: usize) -> EvalOut {
    let mut ws = Workspace::new(&model.cfg);
    let (mut exact, mut total, mut dlg_ok) = (0usize, 0usize, 0usize);
    let mut by: HashMap<String, (usize, usize)> = HashMap::new();
    let mut shown = 0;
    for d in data {
        let mut all = true;
        for (ti, t) in d.turns.iter().enumerate() {
            let prompt = prompt_tokens_think(d, ti, think);
            let (pred, _) = greedy(model, &prompt, &mut ws);
            let act = extract_action(&pred);
            let ok = act == t.action;
            exact += ok as usize;
            total += 1;
            all &= ok;
            for key in [d.lang.clone(), d.subset.clone(), t.kind.clone()] {
                let e = by.entry(key).or_insert((0, 0));
                e.0 += ok as usize; e.1 += 1;
            }
            if !ok && shown < show {
                println!("  X [{} {}] user={:?} pred={:?} gold={:?}", d.lang, t.kind, t.user, act, t.action);
                shown += 1;
            }
        }
        dlg_ok += all as usize;
    }
    let mut parts: Vec<String> = by.iter().map(|(k, (a, b))| format!("{k}:{a}/{b}")).collect();
    parts.sort();
    println!("{label}: dialogues={} turns={} turn_exact={:.1}% dialogue_success={:.1}% {}",
        data.len(), total, 100.0 * exact as f32 / total as f32,
        100.0 * dlg_ok as f32 / data.len() as f32, parts.join(" "));
    EvalOut { turn_exact: exact as f32 / total as f32, dialogue_success: dlg_ok as f32 / data.len() as f32 }
}

fn arg(args: &[String], key: &str, default: &str) -> String {
    args.iter().find_map(|a| a.strip_prefix(&format!("--{key}=")).map(|s| s.to_string()))
        .unwrap_or_else(|| default.into())
}
fn make_eval_sets() -> (Vec<Dialogue>, Vec<Dialogue>) {
    let mut rng = StdRng::seed_from_u64(777);
    let val: Vec<Dialogue> = (0..200).map(|_| gen_dialogue(&mut rng, Mode::Train)).collect();
    let mut rng = StdRng::seed_from_u64(888);
    let mut held: Vec<Dialogue> = (0..100).map(|_| gen_dialogue(&mut rng, Mode::HeldTemplate)).collect();
    held.extend((0..100).map(|_| gen_dialogue(&mut rng, Mode::HeldEntity)));
    (val, held)
}

pub fn run(args: &[String]) {
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "mt-train" => train(args),
        "mt-grpo" => grpo(args),
        "mt-eval" => {
            let think = arg(args, "think", "true") == "true";
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "mt_model.bin"), false);
            let (val, held) = make_eval_sets();
            evaluate(&model, &val, think, "val", 5);
            evaluate(&model, &held, think, "heldout", 5);
        }
        "mt-sample" => {
            let mut rng = StdRng::seed_from_u64(arg(args, "seed", "1").parse().unwrap());
            let d = gen_dialogue(&mut rng, Mode::Train);
            for t in &d.turns {
                println!("USER: {}\nASST: {}\n{}", t.user, assistant_text(t, true),
                    t.tool.as_ref().map(|x| format!("TOOL: {x}")).unwrap_or_default());
            }
        }
        "mt-infer" => {
            // --history="user1|toolresult1|user2" alternating, last is current user
            let think = arg(args, "think", "true") == "true";
            let (model, _, _) = GPT::load_checkpoint_file(&arg(args, "ckpt", "mt_model.bin"), false);
            let hist = arg(args, "history", "");
            let mut prompt = Vec::new();
            let parts: Vec<&str> = hist.split('|').collect();
            for (i, p) in parts.iter().enumerate() {
                if i + 1 == parts.len() {
                    prompt.push(USER);
                    prompt.extend(p.as_bytes().iter().map(|&b| b as usize));
                    prompt.push(ASST);
                } else if i % 2 == 0 {
                    prompt.push(USER);
                    prompt.extend(p.as_bytes().iter().map(|&b| b as usize));
                    prompt.push(ASST);
                    // caller supplies assistant reply inline after ':'? keep simple:
                    // history parts are user, asst, tool, user, asst, tool, user
                } else if i % 3 == 1 {
                    prompt.extend(p.as_bytes().iter().map(|&b| b as usize));
                } else {
                    prompt.push(TOOL);
                    prompt.extend(p.as_bytes().iter().map(|&b| b as usize));
                }
            }
            let mut ws = Workspace::new(&model.cfg);
            let (pred, _) = greedy(&model, &prompt, &mut ws);
            let _ = think;
            println!("{pred}");
        }
        _ => eprintln!("mt commands: mt-train | mt-eval | mt-grpo | mt-infer --history='u|a|t|u' | mt-sample"),
    }
}

fn train(args: &[String]) {
    let steps: usize = arg(args, "steps", "3000").parse().unwrap();
    let batch_size: usize = arg(args, "batch", "16").parse().unwrap();
    let lr_max: f32 = arg(args, "lr", "0.003").parse().unwrap();
    let think = arg(args, "think", "true") == "true";
    let seed: u64 = arg(args, "seed", "42").parse().unwrap();
    let t0 = Instant::now();
    let (val_data, held_data) = make_eval_sets();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut model = GPT::new(config(), true, &mut rng);
    println!("params={} think={think} steps={steps} batch={batch_size}", model.total_params());
    // seq len stats
    let lens: Vec<usize> = val_data.iter().map(|d| dialogue_tokens(d, think).0.len()).collect();
    println!("dialogue tokens avg={} max={}", lens.iter().sum::<usize>() / lens.len(), lens.iter().max().unwrap());
    let mut opt = AdamW::new(model.layout.total, lr_max, 0.9, 0.95, 0.0);
    let mut ws = Workspace::new(&model.cfg);
    for step in 0..steps {
        let batch: Vec<Dialogue> = (0..batch_size).map(|_| gen_dialogue(&mut rng, Mode::Train)).collect();
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        let mut offsets = vec![0usize];
        model.loss_mask.clear();
        for d in &batch {
            let (toks, is_asst) = dialogue_tokens(d, think);
            for i in 0..toks.len() - 1 {
                inputs.push(toks[i]);
                targets.push(toks[i + 1]);
                model.loss_mask.push(is_asst[i + 1]);
            }
            offsets.push(inputs.len());
        }
        model.zero_grad();
        let loss = model.forward_backward(&inputs, &targets, &offsets, &mut ws, 1.0);
        let warmup = 100.0;
        let lr = if (step as f32) < warmup {
            lr_max * (step as f32 + 1.0) / warmup
        } else {
            let p = (step as f32 - warmup) / (steps as f32 - warmup).max(1.0);
            lr_max * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
        };
        model.clip_grad(1.0);
        opt.step(&mut model, Some(lr));
        if step % 100 == 0 || step + 1 == steps {
            println!("step {}/{} loss={:.4} lr={:.5} elapsed={:.0}s", step + 1, steps, loss.ce_loss, lr, t0.elapsed().as_secs_f32());
        }
        if (step + 1) % 1000 == 0 && step + 1 < steps {
            model.loss_mask.clear();
            evaluate(&model, &val_data[..60], think, "val60", 0);
        }
    }
    model.loss_mask.clear();
    model.save_checkpoint(&arg(args, "ckpt", "mt_model.bin"),
        serde_json::json!({"multiturn": true, "think": think, "vocab": VOCAB}), steps, &opt);
    if arg(args, "eval", "true") == "true" {
        evaluate(&model, &val_data, think, "val", 5);
        evaluate(&model, &held_data, think, "heldout", 5);
    }
    println!("train done in {:.0}s", t0.elapsed().as_secs_f32());
}

// ================= GRPO (from SFT, KL-anchored) =================
// Prompt = gold dialogue history up to a random assistant turn.
// Reward: exact action 1.0; else shaping: correct tool/verb 0.15 +
// arg-token F1 * 0.25 (max ~0.4). Unterminated halved.
// KL to frozen SFT reference (--kl, default 0.02; Vision lesson: no-KL harmful).

fn reward_action(pred: &str, gold: &str, terminated: bool) -> f32 {
    let act = extract_action(pred);
    let mut r = if act == gold {
        1.0
    } else {
        let verb = |s: &str| s.split(|c| c == ' ' || c == '(').next().unwrap_or("").to_string()
            + s.split('(').next().unwrap_or("").split_whitespace().last().unwrap_or("");
        let mut v = if verb(&act) == verb(gold) && !act.is_empty() { 0.15 } else { 0.0 };
        let toks = |s: &str| s.split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|x| !x.is_empty()).map(|x| x.to_string()).collect::<Vec<_>>();
        let (pw, gw) = (toks(&act), toks(gold));
        let hit = pw.iter().filter(|w| gw.contains(w)).count() as f32;
        if hit > 0.0 && !pw.is_empty() && !gw.is_empty() {
            let (p, rec) = (hit / pw.len() as f32, hit / gw.len() as f32);
            v += 0.25 * 2.0 * p * rec / (p + rec);
        }
        v
    };
    if !terminated { r *= 0.5; }
    r
}

fn clone_kv(kv: &KvCache, cfg: &ModelConfig) -> KvCache {
    let mut n = KvCache::new(cfg);
    n.k = kv.k.clone(); n.v = kv.v.clone(); n.len = kv.len; n.fused = kv.fused;
    n
}

fn prefill(model: &GPT, prompt: &[usize], ws: &mut Workspace) -> (KvCache, Vec<f32>) {
    let mut kv = KvCache::new(&model.cfg);
    let mut logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits = model.decode_step(tok, pos, &mut kv, ws).to_vec();
    }
    (kv, logits)
}
fn sample_completion(model: &GPT, prompt: &[usize], base: &(KvCache, Vec<f32>), ws: &mut Workspace,
                     rng: &mut StdRng, temp: f32, max_len: usize)
    -> (Vec<usize>, Vec<f32>, String, bool)
{
    let mut kv = clone_kv(&base.0, &model.cfg);
    let mut logits = base.1.clone();
    let mut toks = Vec::new();
    let mut logps = Vec::new();
    let mut terminated = false;
    for i in 0..max_len {
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = logits.iter().map(|&l| (l - mx).exp()).sum();
        let inv_t = 1.0 / temp;
        let mx_t = mx * inv_t;
        let mut probs: Vec<f32> = logits.iter().map(|&l| (l * inv_t - mx_t).exp()).collect();
        let psum: f32 = probs.iter().sum();
        let mut rv: f32 = rng.gen::<f32>() * psum;
        let mut pick = probs.len() - 1;
        for (j, p) in probs.iter_mut().enumerate() {
            rv -= *p;
            if rv <= 0.0 { pick = j; break; }
        }
        logps.push(logits[pick] - mx - sum.ln());
        toks.push(pick);
        if pick == EOS { terminated = true; break; }
        if pick >= 256 { break; }
        if prompt.len() + i >= model.cfg.block_size { break; }
        logits = model.decode_step(pick, prompt.len() + i, &mut kv, ws).to_vec();
    }
    let bytes: Vec<u8> = toks.iter().filter(|&&t| t < 256).map(|&t| t as u8).collect();
    (toks, logps, String::from_utf8_lossy(&bytes).trim().to_string(), terminated)
}

fn grpo(args: &[String]) {
    let steps: usize = arg(args, "steps", "300").parse().unwrap();
    let n_prompts: usize = arg(args, "prompts", "8").parse().unwrap();
    let group: usize = arg(args, "group", "8").parse().unwrap();
    let epochs: usize = arg(args, "epochs", "2").parse().unwrap();
    let lr: f32 = arg(args, "lr", "0.0001").parse().unwrap();
    let clip: f32 = arg(args, "clip", "0.2").parse().unwrap();
    let temp: f32 = arg(args, "temp", "1.0").parse().unwrap();
    let seed: u64 = arg(args, "seed", "1234").parse().unwrap();
    let kl_beta: f32 = arg(args, "kl", "0.02").parse().unwrap();
    let think = arg(args, "think", "true") == "true";
    let ckpt = arg(args, "ckpt", "mt_model_sft.bin");
    let out_ckpt = arg(args, "out-ckpt", "mt_model_grpo.bin");
    let (mut model, mut opt, sft_step) = GPT::load_checkpoint_file(&ckpt, false);
    let mut reference = if kl_beta > 0.0 {
        Some(GPT::load_checkpoint_file(&ckpt, false).0)
    } else { None };
    let (val_data, held_data) = make_eval_sets();
    println!("GRPO from SFT step {sft_step}: steps={steps} prompts={n_prompts} group={group} epochs={epochs} lr={lr} clip={clip} temp={temp} kl={kl_beta} think={think}");
    let t0 = Instant::now();
    let before_val = evaluate(&model, &val_data, think, "val-before", 0);
    let before_held = evaluate(&model, &held_data, think, "heldout-before", 0);
    let mut rng = StdRng::seed_from_u64(seed);
    let mut ws = Workspace::new(&model.cfg);
    let (mut win_r, mut win_exact, mut win_active, mut win_n) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    let mut kind_stats: HashMap<String, (usize, usize)> = HashMap::new();
    for step in 0..steps {
        // fresh dialogues; one random assistant turn each as prompt
        struct Prompt { toks: Vec<usize>, gold: String, kind: String }
        let prompts: Vec<Prompt> = (0..n_prompts).map(|_| {
            let d = gen_dialogue(&mut rng, Mode::Train);
            let ti = rng.gen_range(0..d.turns.len());
            Prompt { toks: prompt_tokens_think(&d, ti, think),
                     gold: d.turns[ti].action.clone(), kind: d.turns[ti].kind.clone() }
        }).collect();
        struct Comp { seq: Vec<usize>, prompt_len: usize, logps: Vec<f32>, reward: f32, exact: bool }
        let mut comps: Vec<Comp> = Vec::new();
        let mut advantages: Vec<f32> = Vec::new();
        let mut active = 0usize;
        for p in &prompts {
            let start = comps.len();
            let base = prefill(&model, &p.toks, &mut ws);
            for _ in 0..group {
                let (toks, logps, text, term) =
                    sample_completion(&model, &p.toks, &base, &mut ws, &mut rng, temp, 120);
                let reward = reward_action(&text, &p.gold, term);
                let exact = extract_action(&text) == p.gold;
                let e = kind_stats.entry(p.kind.clone()).or_insert((0, 0));
                e.0 += exact as usize; e.1 += 1;
                let mut seq = p.toks.clone();
                seq.extend_from_slice(&toks);
                comps.push(Comp { seq, prompt_len: p.toks.len(), logps, reward, exact });
            }
            let g = &comps[start..];
            let mean = g.iter().map(|c| c.reward).sum::<f32>() / g.len() as f32;
            let var = g.iter().map(|c| (c.reward - mean).powi(2)).sum::<f32>() / g.len() as f32;
            if var.sqrt() > 1e-3 { active += 1; }
            for c in g { advantages.push(c.reward - mean); }
        }
        let mean_reward = comps.iter().map(|c| c.reward).sum::<f32>() / comps.len() as f32;
        let exact_rate = comps.iter().filter(|c| c.exact).count() as f32 / comps.len() as f32;
        let mut inputs = Vec::new();
        let mut targets = Vec::new();
        let mut offsets = vec![0usize];
        let mut weights = Vec::new();
        let mut old_logp = Vec::new();
        let norm = 1.0 / (n_prompts * group) as f32;
        for (ci, c) in comps.iter().enumerate() {
            let gen_len = c.logps.len().max(1) as f32;
            for t in 0..c.seq.len() - 1 {
                inputs.push(c.seq[t]);
                targets.push(c.seq[t + 1]);
                if t + 1 >= c.prompt_len {
                    weights.push(advantages[ci] * norm / gen_len);
                    old_logp.push(c.logps[t + 1 - c.prompt_len]);
                } else {
                    weights.push(0.0);
                    old_logp.push(0.0);
                }
            }
            offsets.push(inputs.len());
        }
        let t_tot = inputs.len();
        model.loss_mask.clear();
        let ref_probs: Option<Vec<f32>> = if let Some(reference) = reference.as_mut() {
            reference.eval_loss_batch(&inputs, &targets, &offsets, &mut ws);
            let logits = &ws.inf_logits[..t_tot * VOCAB];
            let mut probs = vec![0.0f32; t_tot * VOCAB];
            for t in 0..t_tot {
                let row = &logits[t * VOCAB..(t + 1) * VOCAB];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for j in 0..VOCAB { let e = (row[j] - mx).exp(); probs[t * VOCAB + j] = e; sum += e; }
                for j in 0..VOCAB { probs[t * VOCAB + j] /= sum; }
            }
            let (mut kl_est, mut kl_n) = (0.0f32, 0usize);
            for t in 0..t_tot {
                if weights[t] != 0.0 {
                    kl_est += old_logp[t] - probs[t * VOCAB + targets[t]].max(1e-12).ln();
                    kl_n += 1;
                }
            }
            if step % 25 == 0 {
                println!("  kl_est={:.4} (completion tokens, vs SFT ref)", kl_est / kl_n.max(1) as f32);
            }
            Some(probs)
        } else { None };
        let mut last_loss = 0.0f32;
        for _ in 0..epochs {
            model.zero_grad();
            let pg = PgLoss { weights: &weights, old_logp: &old_logp, clip_eps: clip,
                kl_beta: kl_beta * norm, ref_probs: ref_probs.as_deref() };
            let sl = model.forward_backward_pg(&inputs, &targets, &offsets, &mut ws, 1.0, Some(&pg));
            last_loss = sl.total_loss;
            model.clip_grad(1.0);
            opt.step(&mut model, Some(lr));
        }
        win_r += mean_reward; win_exact += exact_rate;
        win_active += active as f32 / n_prompts as f32; win_n += 1;
        if (step + 1) % 25 == 0 || step == 0 {
            println!("grpo step {:4}/{} | reward {:.4} | sampled_exact {:.3} | active {}/{} | pg_loss {:.4} | win25 r={:.4} exact={:.3} active={:.2} | {:.0}s",
                step + 1, steps, mean_reward, exact_rate, active, n_prompts, last_loss,
                win_r / win_n as f32, win_exact / win_n as f32, win_active / win_n as f32,
                t0.elapsed().as_secs_f32());
            win_r = 0.0; win_exact = 0.0; win_active = 0.0; win_n = 0;
        }
        if (step + 1) % 100 == 0 && step + 1 < steps {
            evaluate(&model, &val_data[..60], think, &format!("val60@{}", step + 1), 0);
            model.save_checkpoint(&format!("mt_model_grpo_s{}.bin", step + 1),
                serde_json::json!({"mt_grpo_step": step + 1}), step + 1, &opt);
        }
    }
    model.save_checkpoint(&out_ckpt,
        serde_json::json!({"mt_grpo": true, "steps": steps, "lr": lr, "kl": kl_beta}), steps, &opt);
    println!("saved {out_ckpt}");
    let after_val = evaluate(&model, &val_data, think, "val-after", 5);
    let after_held = evaluate(&model, &held_data, think, "heldout-after", 5);
    println!("GRPO delta: val turn {:.1}% -> {:.1}% ({:+.1}) dlg {:.1}% -> {:.1}% | heldout turn {:.1}% -> {:.1}% ({:+.1}) dlg {:.1}% -> {:.1}%",
        100.0 * before_val.turn_exact, 100.0 * after_val.turn_exact,
        100.0 * (after_val.turn_exact - before_val.turn_exact),
        100.0 * before_val.dialogue_success, 100.0 * after_val.dialogue_success,
        100.0 * before_held.turn_exact, 100.0 * after_held.turn_exact,
        100.0 * (after_held.turn_exact - before_held.turn_exact),
        100.0 * before_held.dialogue_success, 100.0 * after_held.dialogue_success);
    let mut ts: Vec<String> = kind_stats.iter()
        .map(|(k, (a, b))| format!("{k}:{a}/{b}={:.1}%", 100.0 * *a as f32 / *b as f32)).collect();
    ts.sort();
    println!("sampled exact by kind (whole run): {}", ts.join(" "));
    println!("grpo done in {:.0}s", t0.elapsed().as_secs_f32());
}
