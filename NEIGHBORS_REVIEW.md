# Neighbor Review

This file is for fast human confirmation of the direct-neighbor map used by the model.

Rules used:

- `direct neighbors` share a border
- `Kyiv City` is treated as adjacent only to `Kyivska oblast`
- `second-ring neighbors` are derived automatically in code from the direct-neighbor map

If you spot a wrong direct neighbor below, that is the one thing to flag. Second-ring neighbors will update automatically.

## Direct neighbors

- `Cherkaska oblast`: `Kirovohradska oblast`, `Kyivska oblast`, `Poltavska oblast`, `Vinnytska oblast`
- `Chernihivska oblast`: `Kyivska oblast`, `Poltavska oblast`, `Sumska oblast`
- `Chernivetska oblast`: `Ivano-Frankivska oblast`, `Khmelnytska oblast`, `Ternopilska oblast`, `Vinnytska oblast`
- `Dnipropetrovska oblast`: `Donetska oblast`, `Kharkivska oblast`, `Khersonska oblast`, `Kirovohradska oblast`, `Mykolaivska oblast`, `Poltavska oblast`, `Zaporizka oblast`
- `Donetska oblast`: `Dnipropetrovska oblast`, `Kharkivska oblast`, `Luhanska oblast`, `Zaporizka oblast`
- `Ivano-Frankivska oblast`: `Chernivetska oblast`, `Lvivska oblast`, `Ternopilska oblast`, `Zakarpatska oblast`
- `Kharkivska oblast`: `Dnipropetrovska oblast`, `Donetska oblast`, `Luhanska oblast`, `Poltavska oblast`, `Sumska oblast`
- `Khersonska oblast`: `Dnipropetrovska oblast`, `Mykolaivska oblast`, `Zaporizka oblast`
- `Khmelnytska oblast`: `Chernivetska oblast`, `Rivnenska oblast`, `Ternopilska oblast`, `Vinnytska oblast`, `Zhytomyrska oblast`
- `Kirovohradska oblast`: `Cherkaska oblast`, `Dnipropetrovska oblast`, `Mykolaivska oblast`, `Odeska oblast`, `Poltavska oblast`, `Vinnytska oblast`
- `Kyiv City`: `Kyivska oblast`
- `Kyivska oblast`: `Cherkaska oblast`, `Chernihivska oblast`, `Kyiv City`, `Poltavska oblast`, `Vinnytska oblast`, `Zhytomyrska oblast`
- `Luhanska oblast`: `Donetska oblast`, `Kharkivska oblast`
- `Lvivska oblast`: `Ivano-Frankivska oblast`, `Rivnenska oblast`, `Ternopilska oblast`, `Volynska oblast`, `Zakarpatska oblast`
- `Mykolaivska oblast`: `Dnipropetrovska oblast`, `Khersonska oblast`, `Kirovohradska oblast`, `Odeska oblast`
- `Odeska oblast`: `Kirovohradska oblast`, `Mykolaivska oblast`, `Vinnytska oblast`
- `Poltavska oblast`: `Cherkaska oblast`, `Chernihivska oblast`, `Dnipropetrovska oblast`, `Kharkivska oblast`, `Kirovohradska oblast`, `Kyivska oblast`, `Sumska oblast`
- `Rivnenska oblast`: `Khmelnytska oblast`, `Lvivska oblast`, `Ternopilska oblast`, `Volynska oblast`, `Zhytomyrska oblast`
- `Sumska oblast`: `Chernihivska oblast`, `Kharkivska oblast`, `Poltavska oblast`
- `Ternopilska oblast`: `Chernivetska oblast`, `Ivano-Frankivska oblast`, `Khmelnytska oblast`, `Lvivska oblast`, `Rivnenska oblast`
- `Vinnytska oblast`: `Cherkaska oblast`, `Chernivetska oblast`, `Khmelnytska oblast`, `Kirovohradska oblast`, `Kyivska oblast`, `Odeska oblast`, `Zhytomyrska oblast`
- `Volynska oblast`: `Lvivska oblast`, `Rivnenska oblast`
- `Zakarpatska oblast`: `Ivano-Frankivska oblast`, `Lvivska oblast`
- `Zaporizka oblast`: `Dnipropetrovska oblast`, `Donetska oblast`, `Khersonska oblast`
- `Zhytomyrska oblast`: `Khmelnytska oblast`, `Kyivska oblast`, `Rivnenska oblast`, `Vinnytska oblast`

## What to confirm quickly

- Do all direct neighbors look geographically correct?
- Is `Kyiv City <-> Kyivska oblast` acceptable for our purposes?
- Do you want any temporary simplification such as removing `Kyiv City` from the geography features?
