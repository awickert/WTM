#pragma once

#include "ArrayPack.hpp"
#include "CreateSNES.hpp"
#include "parameters.hpp"

void fill_vectors_at_start(const Parameters& params, AppCtx& user_context, ArrayPack& arp);
void scatter_static_fields(AppCtx& user_context, ArrayPack& arp);
void scatter_forcing_fields(AppCtx& user_context, ArrayPack& arp);
